"""`traces mirror`: copy historical traces into a Unity Catalog trace location.

Sources: a live MLflow experiment, or a JSONL file holding either native ``Trace.to_json()`` rows
or the scratchpad ``mlflow_export`` rows (``info``, ``request``, ``response``, top-level ``spans``).
Every source record is parsed and validated before the destination is touched, so an incomplete
bundle is reported with zero writes.

Future exports should write ``Trace.to_json()`` per line (or ``Span.to_dict()`` per span):
``Span.to_json()`` does not exist, which is why older exports hold ``_serialize_error`` stubs.
"""

from collections.abc import Callable, Iterator
import base64
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Span, Trace, TraceData, TraceInfo, TraceLocation, TraceState
from mlflow.entities.trace_location import UnityCatalog
from mlflow.exceptions import MlflowException
from mlflow.tracing.constant import SpanAttributeKey
from pydantic import BaseModel, ConfigDict, Field

from claudetracing.mirror_writer import (
    PROVENANCE,
    MirrorCheckpoint,
    MirrorWriteError,
    PreparedTrace,
    await_verification,
    compare_trace,
    default_checkpoint_path,
    fetch_target_trace,
    otel_hex_from_trace_id,
    prepare_trace,
    validate_prepared,
    validate_trace,
    write_trace,
)
from claudetracing.uc import (
    UcBindingError,
    databricks_scope,
    ensure_uc_binding,
    is_databricks_uri,
    parse_uc_location,
    resolve_sql_warehouse_id,
)

RECONSTRUCTED_ATTR = f"{PROVENANCE}.reconstructed"
_FULL_SPAN_KEYS = (
    "trace_id",
    "span_id",
    "name",
    "start_time_unix_nano",
    "end_time_unix_nano",
    "status",
    "attributes",
)


class MirrorDiagnostic(BaseModel):
    kind: str
    message: str
    line: int | None = None
    source_trace_id: str | None = None


class MirrorReport(BaseModel):
    """Counts distinguish source rows, uploaded spans and verified complete traces."""

    source: str
    target: str
    target_experiment_id: str | None = None
    dry_run: bool = False
    scan_cutoff_ms: int | None = None
    source_digest: str | None = None
    traces_scanned: int = 0
    traces_valid: int = 0
    traces_invalid: int = 0
    traces_deferred: int = 0
    spans_declared: int = 0
    spans_incomplete: int = 0
    spans_recovered: int = 0
    spans_reconstructed: int = 0
    traces_written: int = 0
    spans_uploaded: int = 0
    traces_verified: int = 0
    traces_already_present: int = 0
    conflicts: int = 0
    unconfirmed: int = 0
    diagnostics: list[MirrorDiagnostic] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.traces_invalid or self.conflicts or self.unconfirmed)


class SourceRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_trace_id: str
    line: int | None = None
    trace: Trace | None = None
    prepared: PreparedTrace | None = None
    spans_declared: int = 0
    spans_incomplete: int = 0
    spans_recovered: int = 0
    spans_reconstructed: int = 0
    problems: list[str] = Field(default_factory=list)


def _span_id_hex(value: object) -> str | None:
    """Accept 16-hex or base64 (MLflow JSON) span IDs; return 16-hex or None if invalid."""
    if not isinstance(value, str):
        return None
    if len(value) == 16 and all(c in "0123456789abcdef" for c in value.lower()):
        return value.lower()
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError:
        return None
    return raw.hex() if len(raw) == 8 else None


def _is_stub(span_dict: dict) -> bool:
    return "_serialize_error" in span_dict or any(
        k not in span_dict for k in _FULL_SPAN_KEYS
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _scratchpad_info(obj: dict) -> tuple[TraceInfo | None, list[str]]:
    """Adapt the scratchpad envelope's ``info`` (integer-millisecond times) to a TraceInfo."""
    info = obj.get("info")
    if not isinstance(info, dict):
        return None, ["missing 'info' object"]
    problems = []
    trace_id = info.get("trace_id")
    if not isinstance(trace_id, str) or not trace_id:
        problems.append("info.trace_id is missing")
    experiment_id = info.get("experiment_id")
    if not experiment_id:
        problems.append("info.experiment_id is missing")
    if not _is_int(info.get("request_time")):
        problems.append("info.request_time must be integer milliseconds")
    duration = info.get("execution_duration")
    if duration is not None and not _is_int(duration):
        problems.append("info.execution_duration must be integer milliseconds")
    if info.get("state") not in {s.value for s in TraceState}:
        problems.append(f"info.state {info.get('state')!r} is not a trace state")
    if problems:
        return None, problems
    return (
        TraceInfo(
            trace_id=trace_id,
            trace_location=TraceLocation.from_experiment_id(str(experiment_id)),
            request_time=info["request_time"],
            state=TraceState(info["state"]),
            request_preview=obj.get("request"),
            response_preview=obj.get("response"),
            client_request_id=info.get("client_request_id"),
            execution_duration=duration,
            trace_metadata={
                str(k): str(v) for k, v in (info.get("trace_metadata") or {}).items()
            },
            tags={str(k): str(v) for k, v in (info.get("tags") or {}).items()},
        ),
        [],
    )


def _infer_span_type(name: str) -> str:
    if name.startswith("tool_"):
        return "TOOL"
    if name == "llm":
        return "LLM"
    return "UNKNOWN"


def _maybe_json(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _b64(hex_id: str) -> str:
    return base64.b64encode(bytes.fromhex(hex_id)).decode()


def reconstruct_stub_spans(info: TraceInfo, stubs: list[dict]) -> list[Span]:
    """Rebuild a valid root + child span tree from stubs that kept only ``span_id`` and ``name``.

    The first stub is the root (Claude Code's conversation span); the root takes the trace's
    timing and request/response. Children keep their real IDs and names but their payloads and
    timing are unknown, so they are zero-length at the trace start. Every rebuilt span carries
    ``claudetracing.mirror.reconstructed = true``.
    """
    otel_hex = otel_hex_from_trace_id(info.trace_id)
    if otel_hex is None:
        raise ValueError(f"cannot derive an OTel trace ID from {info.trace_id!r}")
    start_ns = info.request_time * 1_000_000
    end_ns = start_ns + (info.execution_duration or 0) * 1_000_000
    root_status = {"OK": "STATUS_CODE_OK", "ERROR": "STATUS_CODE_ERROR"}.get(
        str(info.state), "STATUS_CODE_UNSET"
    )
    root_id = _span_id_hex(stubs[0]["span_id"])
    spans = []
    for index, stub in enumerate(stubs):
        is_root = index == 0
        attrs = {
            SpanAttributeKey.REQUEST_ID: json.dumps(info.trace_id),
            SpanAttributeKey.SPAN_TYPE: json.dumps(
                "AGENT" if is_root else _infer_span_type(stub["name"])
            ),
            RECONSTRUCTED_ATTR: json.dumps(True),
        }
        if is_root and info.request_preview is not None:
            attrs[SpanAttributeKey.INPUTS] = json.dumps(
                _maybe_json(info.request_preview)
            )
        if is_root and info.response_preview is not None:
            attrs[SpanAttributeKey.OUTPUTS] = json.dumps(
                _maybe_json(info.response_preview)
            )
        spans.append(
            Span.from_dict(
                {
                    "trace_id": _b64(otel_hex),
                    "span_id": _b64(_span_id_hex(stub["span_id"]) or ""),
                    "parent_span_id": None if is_root else _b64(root_id or ""),
                    "name": stub["name"],
                    "start_time_unix_nano": start_ns,
                    "end_time_unix_nano": end_ns if is_root else start_ns,
                    "events": [],
                    "status": {
                        "code": root_status if is_root else "STATUS_CODE_UNSET",
                        "message": "",
                    },
                    "attributes": attrs,
                    "links": [],
                }
            )
        )
    return spans


def _rehydrate(
    record: SourceRecord, info: TraceInfo, declared: list[dict], client: MlflowClient
) -> Trace | None:
    """Fetch the exact source trace and check it against the bundle's span IDs and names."""
    try:
        recovered = client.get_trace(info.trace_id)
    except MlflowException as e:
        record.problems.append(f"source trace unavailable for rehydration: {e.message}")
        return None
    if info.experiment_id and recovered.info.experiment_id != info.experiment_id:
        record.problems.append(
            f"source trace is in experiment {recovered.info.experiment_id}, bundle says {info.experiment_id}"
        )
    want = {(_span_id_hex(d.get("span_id")), d.get("name")) for d in declared}
    got = {(s.span_id, s.name) for s in recovered.data.spans}
    if want != got:
        record.problems.append(
            f"source diverged from bundle: {len(want - got)} declared spans missing, "
            f"{len(got - want)} unexpected spans"
        )
        return None
    record.spans_recovered = record.spans_incomplete
    record.spans_incomplete = 0
    # Keep the bundle's export-time tags and metadata; take only the spans from the source.
    return Trace(info=info, data=recovered.data)


def _parse_jsonl_line(
    obj: dict[str, Any],
    line: int,
    *,
    rehydrate_from: MlflowClient | None,
    reconstruct_stubs: bool,
) -> SourceRecord:
    if not isinstance(obj.get("info"), dict):
        return SourceRecord(
            source_trace_id="?", line=line, problems=["row has no 'info' object"]
        )

    if isinstance(obj.get("data"), dict):  # native Trace.to_json()
        try:
            info = TraceInfo.from_dict(obj["info"])
        except (KeyError, TypeError, ValueError, MlflowException) as e:
            return SourceRecord(
                source_trace_id=str(obj["info"].get("trace_id", "?")),
                line=line,
                problems=[f"invalid native trace info: {e}"],
            )
        span_dicts = obj["data"].get("spans") or []
    else:  # scratchpad mlflow_export envelope
        info, problems = _scratchpad_info(obj)
        if info is None:
            return SourceRecord(
                source_trace_id=str(obj["info"].get("trace_id", "?")),
                line=line,
                problems=problems,
            )
        span_dicts = obj.get("spans") or []

    record = SourceRecord(
        source_trace_id=info.trace_id, line=line, spans_declared=len(span_dicts)
    )
    if not isinstance(span_dicts, list) or not all(
        isinstance(d, dict) for d in span_dicts
    ):
        record.problems.append("spans must be a list of objects")
        return record
    bad_ids = [
        d.get("span_id") for d in span_dicts if _span_id_hex(d.get("span_id")) is None
    ]
    if bad_ids:
        record.problems.append(f"invalid span IDs {bad_ids}")
        return record

    stubs = [d for d in span_dicts if _is_stub(d)]
    record.spans_incomplete = len(stubs)
    if not stubs:
        try:
            spans = [Span.from_dict(d) for d in span_dicts]
        except MlflowException as e:
            record.problems.append(
                f"span payload is not a valid MLflow span: {e.message}"
            )
            return record
        record.trace = Trace(info=info, data=TraceData(spans=spans))
    elif rehydrate_from is not None:
        record.trace = _rehydrate(record, info, span_dicts, rehydrate_from)
    elif reconstruct_stubs:
        if len(stubs) != len(span_dicts):
            record.problems.append(
                "mixed complete and stub spans cannot be reconstructed; use --rehydrate-missing"
            )
            return record
        info.tags[RECONSTRUCTED_ATTR] = "true"
        record.trace = Trace(
            info=info, data=TraceData(spans=reconstruct_stub_spans(info, stubs))
        )
        record.spans_reconstructed = len(stubs)
        record.spans_incomplete = 0
    else:
        first_error = next(
            (d.get("_serialize_error") for d in stubs if "_serialize_error" in d), None
        )
        record.problems.append(
            f"{len(stubs)} of {len(span_dicts)} spans are export stubs without payload"
            + (f" ({first_error})" if first_error else "")
            + "; use --rehydrate-missing or --reconstruct-stubs"
        )
    return record


def iter_jsonl_traces(
    path: Path,
    *,
    rehydrate_from: MlflowClient | None = None,
    reconstruct_stubs: bool = False,
) -> Iterator[SourceRecord]:
    """Stream one SourceRecord per non-empty JSONL line, with its line number."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                yield SourceRecord(
                    source_trace_id="?", line=line_no, problems=[f"invalid JSON: {e}"]
                )
                continue
            if not isinstance(obj, dict):
                yield SourceRecord(
                    source_trace_id="?", line=line_no, problems=["row is not an object"]
                )
                continue
            yield _parse_jsonl_line(
                obj,
                line_no,
                rehydrate_from=rehydrate_from,
                reconstruct_stubs=reconstruct_stubs,
            )


def iter_experiment_trace_infos(
    client: MlflowClient, experiment_id: str, *, page_size: int, cutoff_ms: int
) -> Iterator[TraceInfo]:
    """Enumerate every trace ID up to ``cutoff_ms``, following page tokens to exhaustion.

    IDs are enumerated without spans first because bulk span hydration can silently omit
    traces whose artifacts are unreadable; each trace is then fetched and accounted for.
    """
    token = None
    while True:
        page = client.search_traces(
            locations=[experiment_id],
            filter_string=f"timestamp_ms <= {cutoff_ms}",
            max_results=page_size,
            order_by=["timestamp_ms ASC"],
            page_token=token,
            include_spans=False,
        )
        yield from (t.info for t in page)
        token = page.token
        if not token:
            return


def _resolve_source_experiment(
    client: MlflowClient, name: str | None, experiment_id: str | None
):
    """Look the source up without ever creating it."""
    if experiment_id:
        return client.get_experiment(experiment_id)
    if not name:
        raise ValueError("A source experiment name or ID is required.")
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        raise UcBindingError(f"Source experiment '{name}' does not exist.")
    return experiment


def _iter_live_records(
    client: MlflowClient,
    experiment_id: str,
    *,
    page_size: int,
    cutoff_ms: int,
    report: MirrorReport,
) -> Iterator[SourceRecord]:
    for info in iter_experiment_trace_infos(
        client, experiment_id, page_size=page_size, cutoff_ms=cutoff_ms
    ):
        if info.state == TraceState.IN_PROGRESS:
            report.traces_deferred += 1
            report.diagnostics.append(
                MirrorDiagnostic(
                    kind="deferred",
                    message="trace still in progress; a later run will mirror it",
                    source_trace_id=info.trace_id,
                )
            )
            continue
        record = SourceRecord(source_trace_id=info.trace_id)
        try:
            record.trace = client.get_trace(info.trace_id)
        except MlflowException as e:
            record.problems.append(f"could not load source trace: {e.message}")
        else:
            record.spans_declared = len(record.trace.data.spans)
        yield record


def _file_digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def _provision_target(
    target: UnityCatalog,
    *,
    tracking_uri: str,
    target_experiment: str | None,
    sql_warehouse_id: str | None,
) -> tuple[UnityCatalog, str | None]:
    """Return the destination with its physical table names, and the verified experiment ID."""
    from mlflow.tracing.client import TracingClient as MlflowTracingClient

    if target_experiment:
        binding = ensure_uc_binding(
            tracking_uri,
            experiment_name=target_experiment,
            trace_location=target.full_table_prefix,
            sql_warehouse_id=sql_warehouse_id,
        )
        return binding.location, binding.experiment_id
    with databricks_scope(tracking_uri, sql_warehouse_id=sql_warehouse_id):
        location = MlflowTracingClient(
            tracking_uri=tracking_uri
        )._create_or_get_trace_location(target, sql_warehouse_id)
    return location, None


def _mirror_record(
    record: SourceRecord,
    *,
    tracking_uri: str,
    location: UnityCatalog,
    checkpoint: MirrorCheckpoint,
    report: MirrorReport,
) -> None:
    prepared = record.prepared
    assert prepared is not None

    def diag(kind: str, message: str) -> None:
        report.diagnostics.append(
            MirrorDiagnostic(
                kind=kind,
                message=message,
                line=record.line,
                source_trace_id=record.source_trace_id,
            )
        )

    if checkpoint.phase(prepared) == "verified":
        report.traces_already_present += 1
        return
    try:
        existing = compare_trace(
            prepared,
            fetch_target_trace(prepared, tracking_uri=tracking_uri, target=location),
        )
        if existing.status == "verified":
            checkpoint.record(prepared, "verified")
            report.traces_already_present += 1
            return
        if existing.status == "conflict":
            report.conflicts += 1
            diag(
                "conflict", f"destination {prepared.target_trace_id} {existing.detail}"
            )
            return
        repair = (
            set(existing.missing_span_ids) if existing.status == "incomplete" else None
        )
        report.spans_uploaded += write_trace(
            prepared,
            tracking_uri=tracking_uri,
            target=location,
            checkpoint=checkpoint,
            only_span_ids=repair,
        )
        report.traces_written += 1
        result = await_verification(
            prepared, tracking_uri=tracking_uri, target=location
        )
    except (MlflowException, MirrorWriteError) as e:
        report.unconfirmed += 1
        diag("unconfirmed", f"write not confirmed: {e}")
        return
    if result.status == "verified":
        checkpoint.record(prepared, "verified")
        report.traces_verified += 1
    elif result.status == "conflict":
        report.conflicts += 1
        diag("conflict", f"read-back of {prepared.target_trace_id} {result.detail}")
    else:
        report.unconfirmed += 1
        diag(
            "unconfirmed",
            f"read-back of {prepared.target_trace_id} is {result.status} "
            f"({len(result.missing_span_ids)} spans not visible yet); rerun to reconcile",
        )


def mirror_traces(
    *,
    trace_location: str,
    source_experiment: str | None = None,
    source_experiment_id: str | None = None,
    from_jsonl: Path | None = None,
    target_experiment: str | None = None,
    tracking_uri: str | None = None,
    source_tracking_uri: str | None = None,
    sql_warehouse_id: str | None = None,
    rehydrate_missing: bool = False,
    reconstruct_stubs: bool = False,
    dry_run: bool = False,
    checkpoint: Path | None = None,
    page_size: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> MirrorReport:
    """Mirror traces into ``trace_location`` (``catalog.schema.table_prefix``).

    Raises ValueError for invalid arguments and UcBindingError/MlflowException for provisioning
    failures; per-trace outcomes are reported in the returned MirrorReport.
    """
    from mlflow.store.tracking import SEARCH_TRACES_DEFAULT_MAX_RESULTS

    selectors = [s for s in (source_experiment, source_experiment_id, from_jsonl) if s]
    if len(selectors) != 1:
        raise ValueError(
            "Pass exactly one of --source-experiment, --source-experiment-id or --from-jsonl."
        )
    if rehydrate_missing and reconstruct_stubs:
        raise ValueError("Use --rehydrate-missing or --reconstruct-stubs, not both.")
    if (rehydrate_missing or reconstruct_stubs) and from_jsonl is None:
        raise ValueError(
            "--rehydrate-missing and --reconstruct-stubs apply to --from-jsonl."
        )
    target = parse_uc_location(trace_location, require_prefix=True)
    target_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "databricks"
    if not is_databricks_uri(target_uri):
        raise ValueError(
            f"The mirror target must be a Databricks workspace, got '{target_uri}'."
        )
    source_uri = source_tracking_uri or target_uri
    page_size = page_size or SEARCH_TRACES_DEFAULT_MAX_RESULTS
    say = progress or (lambda _msg: None)

    report = MirrorReport(source="", target=target.full_table_prefix, dry_run=dry_run)
    source_experiment_obj = None
    if from_jsonl is not None:
        report.source = f"jsonl:{Path(from_jsonl).resolve()}"
        report.source_digest = _file_digest(Path(from_jsonl))
        source_client = (
            MlflowClient(tracking_uri=source_uri) if rehydrate_missing else None
        )
        records_iter: Iterator[SourceRecord] = iter_jsonl_traces(
            Path(from_jsonl),
            rehydrate_from=source_client,
            reconstruct_stubs=reconstruct_stubs,
        )
    else:
        source_client = MlflowClient(tracking_uri=source_uri)
        source_experiment_obj = _resolve_source_experiment(
            source_client, source_experiment, source_experiment_id
        )
        bound = source_experiment_obj.trace_location
        if bound is not None and bound.full_table_prefix == target.full_table_prefix:
            raise ValueError(
                f"Source experiment {source_experiment_obj.experiment_id} already writes to "
                f"{target.full_table_prefix}; choose a different target prefix."
            )
        report.source = f"experiment:{source_experiment_obj.experiment_id} ({source_experiment_obj.name}) @ {source_uri}"
        report.scan_cutoff_ms = int(time.time() * 1000)
        records_iter = _iter_live_records(
            source_client,
            source_experiment_obj.experiment_id,
            page_size=page_size,
            cutoff_ms=report.scan_cutoff_ms,
            report=report,
        )

    # Pass 1: parse, recover and validate every record before the destination is touched.
    records: list[SourceRecord] = []
    for record in records_iter:
        report.traces_scanned += 1
        if record.trace is not None and not record.problems:
            record.problems.extend(validate_trace(record.trace))
            if not record.problems:
                record.prepared = prepare_trace(record.trace, target=target)
                record.problems.extend(validate_prepared(record.prepared))
        report.spans_declared += record.spans_declared
        report.spans_incomplete += record.spans_incomplete
        report.spans_recovered += record.spans_recovered
        report.spans_reconstructed += record.spans_reconstructed
        if record.problems:
            report.traces_invalid += 1
            report.diagnostics.extend(
                MirrorDiagnostic(
                    kind="invalid",
                    message=p,
                    line=record.line,
                    source_trace_id=record.source_trace_id,
                )
                for p in record.problems
            )
        else:
            report.traces_valid += 1
            records.append(record)
    say(
        f"Scanned {report.traces_scanned} traces: {report.traces_valid} valid, "
        f"{report.traces_invalid} invalid, {report.spans_incomplete} incomplete spans."
    )
    if report.traces_invalid or dry_run:
        return report

    # Pass 2: provision the destination, then write and verify each trace.
    if (
        source_experiment_obj is not None
        and target_experiment
        and source_uri == target_uri
    ):
        same = MlflowClient(tracking_uri=source_uri).get_experiment_by_name(
            target_experiment
        )
        if (
            same is not None
            and same.experiment_id == source_experiment_obj.experiment_id
        ):
            raise ValueError(
                "The target experiment is the source experiment; mirror never binds its source."
            )
    warehouse = resolve_sql_warehouse_id(target_uri, explicit=sql_warehouse_id)
    location, report.target_experiment_id = _provision_target(
        target,
        tracking_uri=target_uri,
        target_experiment=target_experiment,
        sql_warehouse_id=warehouse,
    )
    say(
        f"Writing {len(records)} traces to {location.full_table_prefix} ({location.full_otel_spans_table_name})."
    )

    from mlflow.utils.databricks_utils import get_databricks_workspace_client_config

    with databricks_scope(target_uri, sql_warehouse_id=warehouse):
        workspace = get_databricks_workspace_client_config(target_uri).host
        with MirrorCheckpoint(
            checkpoint or default_checkpoint_path(),
            workspace=workspace,
            target_prefix=location.full_table_prefix,
        ) as cp:
            for index, record in enumerate(records, 1):
                _mirror_record(
                    record,
                    tracking_uri=target_uri,
                    location=location,
                    checkpoint=cp,
                    report=report,
                )
                say(f"[{index}/{len(records)}] {record.source_trace_id}")
    return report
