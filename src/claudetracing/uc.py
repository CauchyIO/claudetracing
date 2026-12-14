"""Unity Catalog trace locations: parsing, SQL warehouse resolution, experiment binding, hook activation.

Databricks stores UC traces in tables named after a ``catalog.schema.table_prefix`` location and ingests
them through its OTLP endpoint (Zerobus Ingest). An MLflow experiment is *linked* to one such prefix; the
link lives in the experiment's ``mlflow.experiment.databricksTraceDestinationPath`` tag. This module owns
creating, verifying and activating that link so every agent writes to the same verified destination.
"""

from collections.abc import Iterator
from contextlib import contextmanager
import logging
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.entities.trace_location import UnityCatalog  # noqa: E402
from pydantic import BaseModel, ConfigDict  # noqa: E402

_logger = logging.getLogger(__name__)

TRACE_LOCATION_ENV = "MLFLOW_TRACE_LOCATION"
SQL_WAREHOUSE_ENV = "MLFLOW_TRACING_SQL_WAREHOUSE_ID"
DESTINATION_PATH_TAG = "mlflow.experiment.databricksTraceDestinationPath"
# Suffixes Databricks appends to a table prefix to name the physical UC tables.
_PHYSICAL_TABLE_SUFFIXES = ("_otel_spans", "_otel_logs", "_annotations")


class UcLocationError(ValueError):
    """A Unity Catalog trace location string is malformed."""


class UcBindingError(RuntimeError):
    """An experiment's Unity Catalog binding is missing, conflicting, or could not be created."""


class UcBinding(BaseModel):
    """A verified link between one MLflow experiment and one UC table prefix."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    tracking_uri: str
    experiment_id: str
    experiment_name: str
    location: UnityCatalog
    sql_warehouse_id: str | None = None

    @property
    def full_table_prefix(self) -> str:
        return self.location.full_table_prefix


def parse_uc_location(value: str, *, require_prefix: bool = False) -> UnityCatalog:
    """Parse ``catalog.schema`` or ``catalog.schema.table_prefix`` into a ``UnityCatalog``.

    A two-part value leaves ``table_prefix`` unset; provisioning then uses the experiment ID.
    """
    parts = [p.strip() for p in (value or "").strip().split(".")]
    if len(parts) not in (2, 3) or not all(parts):
        raise UcLocationError(
            f"Invalid Unity Catalog trace location {value!r}: expected 'catalog.schema' "
            "or 'catalog.schema.table_prefix' with non-empty parts."
        )
    if len(parts) == 2:
        if require_prefix:
            raise UcLocationError(
                f"Trace location {value!r} needs an explicit table prefix: 'catalog.schema.table_prefix'."
            )
        return UnityCatalog(catalog_name=parts[0], schema_name=parts[1])
    catalog, schema, prefix = parts
    for suffix in _PHYSICAL_TABLE_SUFFIXES:
        if prefix.endswith(suffix):
            raise UcLocationError(
                f"Trace location {value!r} names a physical table ('{suffix}'). Pass the table "
                f"prefix instead, e.g. '{catalog}.{schema}.{prefix.removesuffix(suffix)}'."
            )
    return UnityCatalog(catalog_name=catalog, schema_name=schema, table_prefix=prefix)


def location_string(location: UnityCatalog) -> str:
    """Return the dotted form MLflow's ``search_traces(locations=...)`` expects."""
    return (
        location.full_table_prefix
        if location.table_prefix
        else location.schema_location
    )


def profile_from_uri(tracking_uri: str | None) -> str | None:
    """Return the Databricks CLI profile named by ``databricks://<profile>``, if any."""
    uri = tracking_uri or ""
    if not uri.startswith("databricks://"):
        return None
    profile = uri.removeprefix("databricks://").strip("/").split(":", 1)[0]
    return profile or None


def is_databricks_uri(tracking_uri: str | None) -> bool:
    uri = tracking_uri or ""
    return uri == "databricks" or uri.startswith("databricks://")


@contextmanager
def databricks_scope(
    tracking_uri: str, *, sql_warehouse_id: str | None = None
) -> Iterator[None]:
    """Bind the workspace profile and SQL warehouse for one MLflow SDK operation, then restore them.

    MLflow's warehouse preflight builds a default ``WorkspaceClient()``, which reads
    ``DATABRICKS_CONFIG_PROFILE``; a named tracking URI alone would let it pick other credentials.
    """
    updates: dict[str, str] = {}
    if profile := profile_from_uri(tracking_uri):
        updates["DATABRICKS_CONFIG_PROFILE"] = profile
    if sql_warehouse_id:
        updates[SQL_WAREHOUSE_ENV] = sql_warehouse_id
    saved = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _workspace_client(tracking_uri: str, profile: str | None = None):
    from databricks.sdk import WorkspaceClient

    selected = profile or profile_from_uri(tracking_uri)
    return WorkspaceClient(profile=selected) if selected else WorkspaceClient()


def discover_sql_warehouse_id(
    tracking_uri: str, *, profile: str | None = None
) -> str | None:
    """Pick an accessible SQL warehouse in the target workspace, preferring a running one."""
    from databricks.sdk.errors import DatabricksError
    from databricks.sdk.service.sql import State

    try:
        warehouses = list(_workspace_client(tracking_uri, profile).warehouses.list())
    except DatabricksError as e:
        raise UcBindingError(
            f"Could not list SQL warehouses in {tracking_uri}: {e}. Pass --sql-warehouse-id."
        ) from e
    usable = [
        w for w in warehouses if w.id and w.state not in (State.DELETED, State.DELETING)
    ]
    running = [w for w in usable if w.state == State.RUNNING]
    chosen = (running or usable or [None])[0]
    if chosen is None:
        return None
    _logger.info(
        "Auto-selected SQL warehouse %s (%s, state=%s) out of %d usable",
        chosen.id,
        chosen.name,
        chosen.state.value if chosen.state else "unknown",
        len(usable),
    )
    return chosen.id


def resolve_sql_warehouse_id(
    tracking_uri: str,
    *,
    explicit: str | None = None,
    configured: str | None = None,
    profile: str | None = None,
) -> str | None:
    """Resolve the SQL warehouse: flag, then ``MLFLOW_TRACING_SQL_WAREHOUSE_ID``, then project config,
    then discovery in the target Databricks workspace. Returns None when nothing is available."""
    for candidate in (explicit, os.environ.get(SQL_WAREHOUSE_ENV), configured):
        if candidate and candidate.strip():
            return candidate.strip()
    if not is_databricks_uri(tracking_uri):
        return None
    return discover_sql_warehouse_id(tracking_uri, profile=profile)


def verify_sql_warehouse(tracking_uri: str, warehouse_id: str) -> None:
    """Fail with the warehouse ID named if the target workspace cannot see that warehouse."""
    from databricks.sdk.errors import DatabricksError

    try:
        _workspace_client(tracking_uri).warehouses.get(warehouse_id)
    except DatabricksError as e:
        raise UcBindingError(
            f"SQL warehouse '{warehouse_id}' is not usable in {tracking_uri}: {e}"
        ) from e


def _normalize_experiment_name(name: str) -> str:
    return name.removeprefix("/Workspace") if name.startswith("/Workspace/") else name


def _resolve_experiment(client, experiment_name: str | None, experiment_id: str | None):
    """Return exactly one active experiment; create it only when selected by name alone."""
    from mlflow.exceptions import MlflowException

    if experiment_id:
        experiment = client.get_experiment(str(experiment_id))
        if experiment_name and _normalize_experiment_name(
            experiment.name
        ) != _normalize_experiment_name(experiment_name):
            raise UcBindingError(
                f"Experiment ID {experiment_id} is named '{experiment.name}', not '{experiment_name}'."
            )
    elif experiment_name:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            try:
                experiment = client.get_experiment(
                    client.create_experiment(experiment_name)
                )
            except MlflowException as e:
                if e.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                # A concurrent process created it first; use theirs.
                experiment = client.get_experiment_by_name(experiment_name)
    else:
        raise UcBindingError("An experiment name or ID is required.")

    if experiment is None or experiment.lifecycle_stage != "active":
        raise UcBindingError(
            f"Experiment {experiment_name or experiment_id} is not active."
        )
    return experiment


def _binding_from_experiment(
    experiment, expected: UnityCatalog, tracking_uri: str, sql_warehouse_id: str | None
) -> UcBinding:
    raw = experiment.tags.get(DESTINATION_PATH_TAG)
    bound = experiment.trace_location
    if bound is None:
        detail = (
            f"is linked to the schema-level location '{raw}', which claudetracing does not write to"
            if raw
            else "is not linked to a Unity Catalog trace location"
        )
        raise UcBindingError(
            f"Experiment '{experiment.name}' (ID {experiment.experiment_id}) {detail}. "
            "Run `traces init --trace-location catalog.schema[.prefix]`, or use a new experiment."
        )
    matches = (
        bound.full_table_prefix == expected.full_table_prefix
        if expected.table_prefix
        else bound.schema_location == expected.schema_location
    )
    if not matches:
        raise UcBindingError(
            f"Experiment '{experiment.name}' (ID {experiment.experiment_id}) is linked to "
            f"'{bound.full_table_prefix}', not '{location_string(expected)}'."
        )
    if not bound.full_otel_spans_table_name:
        raise UcBindingError(
            f"Experiment {experiment.experiment_id} is linked to '{bound.full_table_prefix}' "
            "but Databricks reported no spans table for it."
        )
    return UcBinding(
        tracking_uri=tracking_uri,
        experiment_id=str(experiment.experiment_id),
        experiment_name=experiment.name,
        location=bound,
        sql_warehouse_id=sql_warehouse_id,
    )


def ensure_uc_binding(
    tracking_uri: str,
    *,
    experiment_name: str | None = None,
    experiment_id: str | None = None,
    trace_location: str,
    sql_warehouse_id: str | None,
    profile: str | None = None,
) -> UcBinding:
    """Provision (or reuse) the experiment's link to a UC table prefix and verify it by re-reading.

    A two-part ``catalog.schema`` uses the experiment ID as the table prefix. The returned binding
    always carries the resolved three-part prefix the TypeScript agents require.
    A failed link never deletes the experiment; a rerun resumes against it.
    """
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    from mlflow.tracing.client import TracingClient as MlflowTracingClient

    uri = f"databricks://{profile}" if profile else tracking_uri
    if not is_databricks_uri(uri):
        raise UcBindingError(
            f"Unity Catalog trace locations need a Databricks tracking URI, got '{uri}'."
        )
    requested = parse_uc_location(trace_location)
    if not sql_warehouse_id:
        raise UcBindingError(
            f"No SQL warehouse found for {uri}. Pass --sql-warehouse-id or set {SQL_WAREHOUSE_ENV}."
        )

    with databricks_scope(uri, sql_warehouse_id=sql_warehouse_id):
        verify_sql_warehouse(uri, sql_warehouse_id)
        client = MlflowClient(tracking_uri=uri)
        experiment = _resolve_experiment(client, experiment_name, experiment_id)
        target = UnityCatalog(
            catalog_name=requested.catalog_name,
            schema_name=requested.schema_name,
            table_prefix=requested.table_prefix or str(experiment.experiment_id),
        )
        existing = experiment.tags.get(DESTINATION_PATH_TAG)
        if existing is None:
            tracing = MlflowTracingClient(tracking_uri=uri)
            try:
                resolved = tracing._create_or_get_trace_location(
                    target, sql_warehouse_id
                )
                tracing._link_trace_location(
                    experiment_id=str(experiment.experiment_id), location=resolved
                )
            except MlflowException as e:
                raise UcBindingError(
                    f"Experiment '{experiment.name}' (ID {experiment.experiment_id}) exists, but "
                    f"linking it to '{target.full_table_prefix}' failed: {e.message} "
                    "The experiment was kept; fix the cause and rerun to resume against it, "
                    "or choose a new destination experiment."
                ) from e
        elif existing != target.full_table_prefix:
            raise UcBindingError(
                f"Experiment '{experiment.name}' (ID {experiment.experiment_id}) is already "
                f"linked to '{existing}', not '{target.full_table_prefix}'."
            )
        refreshed = client.get_experiment(str(experiment.experiment_id))
        return _binding_from_experiment(refreshed, target, uri, sql_warehouse_id)


def get_uc_binding(
    tracking_uri: str,
    *,
    experiment_id: str,
    expected_location: str,
    sql_warehouse_id: str | None = None,
    profile: str | None = None,
) -> UcBinding:
    """Read-only check that ``experiment_id`` is linked to ``expected_location``."""
    from mlflow import MlflowClient

    uri = f"databricks://{profile}" if profile else tracking_uri
    expected = parse_uc_location(expected_location)
    with databricks_scope(uri, sql_warehouse_id=sql_warehouse_id):
        experiment = MlflowClient(tracking_uri=uri).get_experiment(str(experiment_id))
    return _binding_from_experiment(experiment, expected, uri, sql_warehouse_id)


def activate_hook_experiment() -> None:
    """Point MLflow at the configured experiment before a Python hook exports a transcript.

    Without ``MLFLOW_TRACE_LOCATION`` this is MLflow's own ``setup_mlflow()``. With it, the
    experiment's UC binding is verified read-only and activated; any mismatch raises so the
    caller exports nothing rather than writing to the legacy experiment store.
    """
    import mlflow
    from mlflow.claude_code.tracing import setup_mlflow

    location = os.environ.get(TRACE_LOCATION_ENV, "").strip()
    if not location:
        setup_mlflow()
        return

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or "databricks"
    experiment_id = os.environ.get("MLFLOW_EXPERIMENT_ID")
    if not experiment_id:
        raise UcBindingError(
            f"{TRACE_LOCATION_ENV}={location} is set without MLFLOW_EXPERIMENT_ID; rerun `traces init`."
        )
    binding = get_uc_binding(
        tracking_uri,
        experiment_id=experiment_id,
        expected_location=location,
        sql_warehouse_id=os.environ.get(SQL_WAREHOUSE_ENV),
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_id=experiment_id, trace_location=binding.location)
