"""MLflow tracing client wrapper."""

from contextlib import nullcontext
from datetime import datetime, timedelta
import os
import re

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.entities import Trace  # noqa: E402
from mlflow.tracing.utils import construct_trace_id_v4, parse_trace_id_v4  # noqa: E402

from claudetracing.models import SpanInfo, TraceData, TraceInfo  # noqa: E402
from claudetracing.uc import (  # noqa: E402
    SQL_WAREHOUSE_ENV,
    TRACE_LOCATION_ENV,
    databricks_scope,
    is_databricks_uri,
    location_string,
    parse_uc_location,
)

_OTEL_TRACE_ID_HEX = re.compile(r"[0-9a-f]{32}")


def _is_uc(locations: list[str] | None) -> bool:
    return bool(locations) and any("." in loc for loc in locations or [])


class TracingClient:
    """Client for retrieving MLflow traces from coding-agent sessions, in experiments or UC tables."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        *,
        trace_location: str | None = None,
        sql_warehouse_id: str | None = None,
    ):
        """Initialize the tracing client.

        Args:
            tracking_uri: MLflow tracking URI. If None, uses MLFLOW_TRACKING_URI, or 'databricks'
                when only a UC trace location is given.
            trace_location: Explicit UC location ('catalog.schema.prefix', or 'catalog.schema'
                for the historical schema-linked layout) to search instead of an experiment.
            sql_warehouse_id: SQL warehouse for UC reads. Defaults to MLFLOW_TRACING_SQL_WAREHOUSE_ID.
        """
        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
        if trace_location:
            parse_uc_location(trace_location)
            uri = uri or "databricks"
            if not is_databricks_uri(uri):
                raise ValueError(
                    f"--trace-location needs a Databricks tracking URI, got '{uri}'."
                )
        if uri:
            mlflow.set_tracking_uri(uri)
        self._tracking_uri = uri
        self._trace_location = trace_location
        self._sql_warehouse_id = sql_warehouse_id or os.environ.get(SQL_WAREHOUSE_ENV)
        self._client = MlflowClient(tracking_uri=uri)

    def _scope(self):
        """Bind the warehouse and workspace profile for UC reads, including span hydration."""
        if is_databricks_uri(self._tracking_uri):
            return databricks_scope(
                self._tracking_uri or "databricks",
                sql_warehouse_id=self._sql_warehouse_id,
            )
        return nullcontext()

    def list_experiments(self) -> list[dict]:
        """List all available experiments.

        Returns:
            List of experiment info dicts with id, name, and artifact_location.
        """
        experiments = self._client.search_experiments()
        return [
            {
                "id": exp.experiment_id,
                "name": exp.name,
                "artifact_location": exp.artifact_location,
            }
            for exp in experiments
        ]

    def get_experiment_id(self, experiment_name: str) -> str | None:
        """Get experiment ID by name.

        Args:
            experiment_name: Name of the experiment.

        Returns:
            Experiment ID or None if not found.
        """
        exp = self._client.get_experiment_by_name(experiment_name)
        return exp.experiment_id if exp else None

    def _ambient_uc_location(self) -> str | None:
        """Resolve MLFLOW_TRACE_LOCATION from the project/env into a searchable UC location."""
        raw = os.environ.get(TRACE_LOCATION_ENV, "").strip()
        if not raw:
            return None
        location = parse_uc_location(raw)
        if location.table_prefix:
            return location.full_table_prefix

        # A two-part value written by an older init: use the configured experiment's actual
        # binding rather than silently searching every table in the schema.
        correction = (
            f"{TRACE_LOCATION_ENV}={raw} is a two-part location. Rerun `traces init "
            f"--trace-location {raw}` to record the experiment's resolved table prefix."
        )
        exp_id = os.environ.get("MLFLOW_EXPERIMENT_ID")
        if not exp_id and (name := os.environ.get("MLFLOW_EXPERIMENT_NAME")):
            exp_id = self.get_experiment_id(name)
        if not exp_id:
            raise ValueError(correction)
        bound = self._client.get_experiment(exp_id).trace_location
        if bound is None or bound.schema_location != location.schema_location:
            raise ValueError(
                f"{correction} Experiment {exp_id} is not linked to {raw}."
            )
        return bound.full_table_prefix

    def resolve_locations(
        self,
        experiment_name: str | None = None,
        experiment_id: str | None = None,
        *,
        trace_location: str | None = None,
    ) -> list[str] | None:
        """Resolve search locations: explicit UC location, explicit experiment, configured UC
        location, then configured experiment."""
        explicit = trace_location or self._trace_location
        if explicit:
            if experiment_name or experiment_id:
                raise ValueError(
                    "Select either a trace location or an experiment, not both."
                )
            return [location_string(parse_uc_location(explicit))]

        exp_id = experiment_id
        exp_name = experiment_name

        if not exp_id and not exp_name:
            if uc_location := self._ambient_uc_location():
                return [uc_location]
            exp_id = os.environ.get("MLFLOW_EXPERIMENT_ID")
            exp_name = os.environ.get("MLFLOW_EXPERIMENT_NAME")

        if exp_name and not exp_id:
            exp_id = self.get_experiment_id(exp_name)
            if not exp_id:
                return []

        if not exp_id and is_databricks_uri(self._tracking_uri):
            raise ValueError(
                "No experiment or trace location selected. Pass --experiment, --experiment-id "
                "or --trace-location, or run `traces init` in this project."
            )
        return [exp_id] if exp_id else None

    def _search(
        self,
        locations: list[str] | None,
        filter_string: str | None,
        max_results: int,
        order_by: list[str] | None,
    ) -> list[TraceData]:
        default_order = (
            ["timestamp_ms DESC"] if _is_uc(locations) else ["timestamp DESC"]
        )
        with self._scope():
            traces = self._client.search_traces(
                locations=locations,
                filter_string=filter_string,
                max_results=max_results,
                order_by=order_by or default_order,
            )
        return [self._convert_trace(t) for t in traces]

    def search_traces(
        self,
        experiment_name: str | None = None,
        experiment_id: str | None = None,
        filter_string: str | None = None,
        max_results: int = 100,
        order_by: list[str] | None = None,
        *,
        trace_location: str | None = None,
    ) -> list[TraceData]:
        """Search for traces in an experiment or UC trace location.

        Args:
            experiment_name: Name of the experiment to search.
            experiment_id: ID of the experiment (alternative to name).
            filter_string: MLflow filter string for traces.
            max_results: Maximum number of traces to return.
            order_by: List of fields to order by (e.g., ["timestamp DESC"]).
            trace_location: Explicit UC location to search instead of an experiment.

        Returns:
            List of TraceData objects.
        """
        locations = self.resolve_locations(
            experiment_name=experiment_name,
            experiment_id=experiment_id,
            trace_location=trace_location,
        )
        if locations == []:
            return []
        return self._search(locations, filter_string, max_results, order_by)

    def search_traces_by_time(
        self,
        experiment_name: str | None = None,
        experiment_id: str | None = None,
        hours: int | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        max_results: int = 100,
        *,
        trace_location: str | None = None,
    ) -> list[TraceData]:
        """Search for traces within a time range."""
        locations = self.resolve_locations(
            experiment_name=experiment_name,
            experiment_id=experiment_id,
            trace_location=trace_location,
        )
        if locations == []:
            return []

        if hours:
            since = datetime.now() - timedelta(hours=hours)

        key = "trace.timestamp_ms" if _is_uc(locations) else "timestamp"
        filter_parts = []
        if since:
            filter_parts.append(f"{key} >= {int(since.timestamp() * 1000)}")
        if until:
            filter_parts.append(f"{key} <= {int(until.timestamp() * 1000)}")

        filter_string = " AND ".join(filter_parts) if filter_parts else None
        return self._search(locations, filter_string, max_results, None)

    def get_trace(
        self, trace_id: str, *, trace_location: str | None = None
    ) -> TraceData | None:
        """Get a single trace by ID.

        A raw 32-hex OTel trace ID is qualified as ``trace:/<location>/<hex>`` when a UC location
        is selected; ``trace:/...`` and legacy ``tr-...`` IDs are used as given.
        """
        explicit = trace_location or self._trace_location
        explicit_loc = (
            location_string(parse_uc_location(explicit)) if explicit else None
        )
        qualified = trace_id
        if trace_id.startswith("trace:/"):
            location, _ = parse_trace_id_v4(trace_id)
            if explicit_loc and location != explicit_loc:
                raise ValueError(
                    f"Trace ID {trace_id} belongs to '{location}', not '{explicit_loc}'."
                )
        elif _OTEL_TRACE_ID_HEX.fullmatch(trace_id):
            uc_location = explicit_loc or self._ambient_uc_location()
            if uc_location:
                qualified = construct_trace_id_v4(uc_location, trace_id)

        with self._scope():
            trace = self._client.get_trace(qualified)
        return self._convert_trace(trace) if trace else None

    def _convert_trace(self, trace: Trace) -> TraceData:
        """Convert MLflow Trace entity to TraceData model."""
        trace_id = getattr(trace.info, "trace_id", None) or trace.info.request_id or ""
        location = trace.info.trace_location
        uc_location = (
            location.uc_table_prefix.full_table_prefix
            if location.uc_table_prefix
            else (location.uc_schema.schema_location if location.uc_schema else None)
        )
        info = TraceInfo(
            trace_id=trace_id,
            request_id=trace.info.request_id,
            experiment_id=trace.info.experiment_id,
            timestamp=datetime.fromtimestamp(trace.info.timestamp_ms / 1000)
            if trace.info.timestamp_ms
            else None,
            execution_time_ms=trace.info.execution_time_ms,
            status=str(trace.info.status) if trace.info.status else None,
            tags=dict(trace.info.tags) if trace.info.tags else {},
            trace_metadata=dict(trace.info.trace_metadata or {}),
            trace_location=uc_location,
            client_request_id=trace.info.client_request_id,
        )

        spans = []
        if trace.data and trace.data.spans:
            for span in trace.data.spans:
                raw_inputs = span.inputs
                inputs = (
                    dict(raw_inputs)
                    if isinstance(raw_inputs, dict)
                    else (str(raw_inputs) if raw_inputs is not None else {})
                )
                raw_outputs = span.outputs
                outputs = (
                    dict(raw_outputs)
                    if isinstance(raw_outputs, dict)
                    else (str(raw_outputs) if raw_outputs is not None else {})
                )
                spans.append(
                    SpanInfo(
                        span_id=span.span_id,
                        name=span.name,
                        span_type=str(span.span_type)
                        if getattr(span, "span_type", None)
                        else None,
                        parent_id=span.parent_id,
                        start_time=datetime.fromtimestamp(span.start_time_ns / 1e9)
                        if span.start_time_ns
                        else None,
                        end_time=datetime.fromtimestamp(span.end_time_ns / 1e9)
                        if span.end_time_ns
                        else None,
                        status=str(span.status.status_code.name)
                        if getattr(span.status, "status_code", None)
                        else (str(span.status) if span.status else None),
                        inputs=inputs,
                        outputs=outputs,
                        attributes=dict(span.attributes) if span.attributes else {},
                    )
                )

        return TraceData(info=info, spans=spans)
