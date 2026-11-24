"""Write historical traces into a Unity Catalog trace location, and verify them by reading back.

The two halves of a UC trace go through Databricks' own contracts:
  - trace info: ``TracingClient.start_trace`` with a V4 ``TraceInfo``
    (``/api/4.0/mlflow/traces/{location}/{otel_trace_id}/info``);
  - spans: an OTLP ``ExportTraceServiceRequest`` protobuf POSTed to ``/api/2.0/otel/v1/traces``
    with ``X-Databricks-UC-Table-Name`` naming the physical spans table (Zerobus Ingest).

``MlflowClient._log_trace`` / ``copy_trace_to_experiment`` are deliberately not used: they mint new
trace IDs and drop ``mlflow.*`` tags, losing the identity and authorship this mirror preserves.
"""

from collections import Counter, defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Literal

from mlflow.entities import Span, Trace, TraceInfo, TraceLocation
from mlflow.entities.trace_location import UnityCatalog
from mlflow.tracing.constant import (
    MAX_CHARS_IN_TRACE_INFO_METADATA,
    MAX_CHARS_IN_TRACE_INFO_TAGS_KEY,
    MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE,
    TRACE_SCHEMA_VERSION_KEY,
    SpanAttributeKey,
    TraceMetadataKey,
)
from mlflow.tracing.utils import construct_trace_id_v4, parse_trace_id_v4
from opentelemetry.sdk.resources import Resource
from pydantic import BaseModel, ConfigDict, Field

_logger = logging.getLogger(__name__)

PROVENANCE = "claudetracing.mirror"
# Source tags that point at legacy storage; kept only as namespaced provenance so they can
# never redirect a UC read back to the source experiment's artifacts.
_SOURCE_STORAGE_TAGS = ("mlflow.artifactLocation", "mlflow.trace.spansLocation")
OTLP_TRACES_ENDPOINT = "/api/2.0/otel/v1/traces"
UC_TABLE_HEADER = "X-Databricks-UC-Table-Name"


class MirrorWriteError(RuntimeError):
    """Databricks did not confirm a write."""


class PreparedTrace(BaseModel):
    """A source trace rebound to its destination identity, ready to write and compare."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_trace_id: str
    target_trace_id: str
    info: TraceInfo
    span_groups: list[tuple[Resource | None, list[Span]]]
    digest: str
    expected_spans: dict[str, str]

    @property
    def spans(self) -> list[Span]:
        return [span for _, spans in self.span_groups for span in spans]


class VerificationResult(BaseModel):
    status: Literal["verified", "missing", "incomplete", "conflict"]
    missing_span_ids: list[str] = Field(default_factory=list)
    detail: str = ""


def otel_hex_from_trace_id(trace_id: str | None) -> str | None:
    """Return the 32-hex OTel trace ID embedded in ``tr-<hex>`` or ``trace:/<loc>/<hex>``."""
    if not trace_id:
        return None
    _, tid = parse_trace_id_v4(trace_id)
    hex_id = (tid or "").removeprefix("tr-")
    return (
        hex_id
        if len(hex_id) == 32 and all(c in "0123456789abcdef" for c in hex_id)
        else None
    )


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def span_fingerprint(span: Span) -> str:
    """Digest of the span's identity, timing, status, attributes and events (decoded values)."""
    payload = {
        "parent_id": span.parent_id,
        "name": span.name,
        "start": span.start_time_ns,
        "end": span.end_time_ns,
        "status": [span.status.status_code.value, span.status.description or ""],
        "attributes": {
            k: v for k, v in span.attributes.items() if k != SpanAttributeKey.REQUEST_ID
        },
        "events": [[e.name, e.timestamp, e.attributes] for e in span.events],
    }
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def _rebind_span(span: Span, target_trace_id: str, root_attrs: dict[str, str]) -> Span:
    data = span.to_dict()
    attributes = dict(data["attributes"])
    attributes[SpanAttributeKey.REQUEST_ID] = json.dumps(target_trace_id)
    for key, value in root_attrs.items():
        attributes.setdefault(key, value)
    data["attributes"] = attributes
    return Span.from_dict(data)


def prepare_trace(source: Trace, *, target: UnityCatalog) -> PreparedTrace:
    """Rebind a validated source trace to ``trace:/<target prefix>/<otel hex>``.

    Keeps the OTel trace and span IDs, timings, tags and metadata; records the source trace ID,
    experiment and schema version as ``claudetracing.mirror.*`` provenance metadata.
    """
    src = source.info
    prefix = target.full_table_prefix
    otel_hex = source.data.spans[0]._trace_id
    target_trace_id = construct_trace_id_v4(prefix, otel_hex)

    tags = {
        (f"{PROVENANCE}.source.{k}" if k in _SOURCE_STORAGE_TAGS else k): v
        for k, v in src.tags.items()
    }
    metadata = dict(src.trace_metadata)
    if TRACE_SCHEMA_VERSION_KEY in metadata:
        metadata[f"{PROVENANCE}.source_schema_version"] = metadata[
            TRACE_SCHEMA_VERSION_KEY
        ]
    metadata[TRACE_SCHEMA_VERSION_KEY] = "4"
    metadata[f"{PROVENANCE}.source_trace_id"] = src.trace_id
    if src.experiment_id:
        metadata[f"{PROVENANCE}.source_experiment_id"] = str(src.experiment_id)

    info = TraceInfo(
        trace_id=target_trace_id,
        trace_location=TraceLocation.from_databricks_uc_table_prefix(
            *prefix.split(".")
        ),
        request_time=src.request_time,
        state=src.state,
        request_preview=src.request_preview,
        response_preview=src.response_preview,
        client_request_id=src.client_request_id,
        execution_duration=src.execution_duration,
        trace_metadata=metadata,
        tags=tags,
    )

    # Root carries user/session as OTel attributes, as MLflow's UC span processor does.
    root_attrs = {
        attr: metadata[meta]
        for meta, attr in (
            (TraceMetadataKey.TRACE_USER, SpanAttributeKey.USER_ID),
            (TraceMetadataKey.TRACE_SESSION, SpanAttributeKey.SESSION_ID),
        )
        if metadata.get(meta)
    }
    groups: dict[tuple, tuple[Resource | None, list[Span]]] = {}
    ordered = sorted(source.data.spans, key=lambda s: s.parent_id is None)  # root last
    for span in ordered:
        resource = getattr(span._span, "resource", None)
        key = tuple(sorted((resource.attributes if resource else {}).items()))
        rebound = _rebind_span(
            span, target_trace_id, root_attrs if span.parent_id is None else {}
        )
        groups.setdefault(key, (resource, []))[1].append(rebound)
    span_groups = list(groups.values())

    expected = {
        span.span_id: span_fingerprint(
            Span.from_otel_proto(span.to_otel_proto(), prefix)
        )
        for _, spans in span_groups
        for span in spans
    }
    digest = hashlib.sha256(
        _canonical({"info": info.to_dict(), "spans": sorted(expected.items())}).encode()
    ).hexdigest()
    return PreparedTrace(
        source_trace_id=src.trace_id,
        target_trace_id=target_trace_id,
        info=info,
        span_groups=span_groups,
        digest=digest,
        expected_spans=expected,
    )


def validate_trace(trace: Trace) -> list[str]:
    """Structural problems that would make a copy unfaithful: IDs, tree shape, completeness."""
    spans = trace.data.spans
    if not spans:
        return ["trace has no spans"]
    problems: list[str] = []
    counts = Counter(s.span_id for s in spans)
    if dupes := sorted(sid for sid, n in counts.items() if n > 1):
        problems.append(f"duplicate span IDs {dupes}")
    otel_ids = {s._trace_id for s in spans}
    if len(otel_ids) != 1:
        problems.append(f"spans belong to {len(otel_ids)} different OTel traces")
    info_hex = otel_hex_from_trace_id(trace.info.trace_id)
    if info_hex and info_hex not in otel_ids:
        problems.append(
            f"trace ID {trace.info.trace_id} does not match its spans' OTel trace ID"
        )
    by_id = {s.span_id: s for s in spans}
    roots = [s for s in spans if s.parent_id is None]
    if len(roots) != 1:
        problems.append(f"expected exactly one root span, found {len(roots)}")
    missing = sorted(
        {s.parent_id for s in spans if s.parent_id and s.parent_id not in by_id}
    )
    if missing:
        problems.append(f"spans reference missing parents {missing}")
    if len(roots) == 1 and not missing and not dupes:
        children: dict[str, list[str]] = defaultdict(list)
        for s in spans:
            if s.parent_id:
                children[s.parent_id].append(s.span_id)
        seen: set[str] = set()
        stack = [roots[0].span_id]
        while stack:
            sid = stack.pop()
            if sid not in seen:
                seen.add(sid)
                stack.extend(children[sid])
        if len(seen) != len(by_id):
            problems.append("span tree has cycles or spans detached from the root")
    if unfinished := [s.span_id for s in spans if s.end_time_ns is None]:
        problems.append(f"spans without an end time {unfinished}")
    if trace.info.assessments:
        problems.append(
            f"{len(trace.info.assessments)} assessments cannot be mirrored yet"
        )
    return problems


def validate_prepared(prepared: PreparedTrace) -> list[str]:
    """Values the V4 serializer would silently truncate are fidelity failures, not writes."""
    problems = []
    for key, value in prepared.info.trace_metadata.items():
        if max(len(key), len(str(value))) > MAX_CHARS_IN_TRACE_INFO_METADATA:
            problems.append(
                f"metadata {key!r} exceeds {MAX_CHARS_IN_TRACE_INFO_METADATA} characters"
            )
    for key, value in prepared.info.tags.items():
        if len(key) > MAX_CHARS_IN_TRACE_INFO_TAGS_KEY:
            problems.append(
                f"tag key {key!r} exceeds {MAX_CHARS_IN_TRACE_INFO_TAGS_KEY} characters"
            )
        if len(str(value)) > MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE:
            problems.append(
                f"tag {key!r} exceeds {MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE} characters"
            )
    return problems


def compare_trace(
    prepared: PreparedTrace, readback: Trace | None
) -> VerificationResult:
    """Compare a destination read-back against the prepared trace, span by span."""
    if readback is None:
        return VerificationResult(
            status="missing", missing_span_ids=sorted(prepared.expected_spans)
        )
    want, got = prepared.info, readback.info
    info_diffs = [
        name
        for name, a, b in (
            ("request_time", want.request_time, got.request_time),
            ("execution_duration", want.execution_duration, got.execution_duration),
            ("state", want.state, got.state),
        )
        if a != b
    ]
    info_diffs += [f"tag {k}" for k, v in want.tags.items() if got.tags.get(k) != v]
    info_diffs += [
        f"metadata {k}"
        for k, v in want.trace_metadata.items()
        if got.trace_metadata.get(k) != v
    ]
    actual = {s.span_id: span_fingerprint(s) for s in readback.data.spans}
    span_diffs = sorted(
        sid for sid, fp in actual.items() if prepared.expected_spans.get(sid) != fp
    )
    if info_diffs or span_diffs:
        return VerificationResult(
            status="conflict",
            detail=f"differs in {info_diffs + [f'span {s}' for s in span_diffs]}",
        )
    missing = sorted(set(prepared.expected_spans) - set(actual))
    if missing:
        return VerificationResult(status="incomplete", missing_span_ids=missing)
    return VerificationResult(status="verified")


def fetch_target_trace(
    prepared: PreparedTrace, *, tracking_uri: str, target: UnityCatalog
) -> Trace | None:
    """One read of the destination; None when the trace is absent (access errors propagate)."""
    from mlflow.tracing.client import TracingClient as MlflowTracingClient

    traces = MlflowTracingClient(tracking_uri=tracking_uri).store.batch_get_traces(
        [prepared.target_trace_id], target.full_table_prefix
    )
    return traces[0] if traces else None


def await_verification(
    prepared: PreparedTrace, *, tracking_uri: str, target: UnityCatalog
) -> VerificationResult:
    """Read back until verified or conflicting, within MLflow's own get-trace visibility window
    (MLFLOW_GET_TRACE_OTEL_* settings)."""
    from mlflow.environment_variables import (
        MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS,
        MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS,
        MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS,
    )

    deadline = time.monotonic() + MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS.get()
    interval = MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS.get()
    while True:
        result = compare_trace(
            prepared,
            fetch_target_trace(prepared, tracking_uri=tracking_uri, target=target),
        )
        remaining = deadline - time.monotonic()
        if result.status in ("verified", "conflict") or remaining <= 0:
            return result
        time.sleep(min(interval, remaining))
        interval = min(
            interval * 2, MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS.get()
        )


def _post_spans(
    client,
    tracking_uri: str,
    target: UnityCatalog,
    prepared: PreparedTrace,
    only_span_ids: set[str] | None,
) -> int:
    from google.protobuf import json_format
    from mlflow.tracing.utils.otlp import resource_to_otel_proto
    from mlflow.utils.databricks_utils import get_databricks_workspace_client_config
    from mlflow.utils.rest_utils import http_request, verify_rest_response
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
        ExportTraceServiceResponse,
    )

    spans_table = target.full_otel_spans_table_name
    if not spans_table:
        raise MirrorWriteError(
            f"Databricks reported no spans table for {target.full_table_prefix}."
        )
    request = ExportTraceServiceRequest()
    sent = 0
    for resource, spans in prepared.span_groups:
        selected = [
            s for s in spans if only_span_ids is None or s.span_id in only_span_ids
        ]
        if not selected:
            continue
        resource_spans = request.resource_spans.add()
        resource_spans.resource.CopyFrom(resource_to_otel_proto(resource))
        resource_spans.scope_spans.add().spans.extend(
            s.to_otel_proto() for s in selected
        )
        sent += len(selected)
    if not sent:
        return 0

    config = get_databricks_workspace_client_config(tracking_uri)
    response = http_request(
        host_creds=client.store.get_host_creds(),
        endpoint=OTLP_TRACES_ENDPOINT,
        method="POST",
        data=request.SerializeToString(),
        extra_headers={
            "Content-Type": "application/x-protobuf",
            UC_TABLE_HEADER: spans_table,
            **config.authenticate(),
        },
    )
    verify_rest_response(response, OTLP_TRACES_ENDPOINT)

    # MLflow requires a JSON body here (an empty one becomes "{}"): OTLP/HTTP JSON encoding.
    result = ExportTraceServiceResponse()
    json_format.Parse(response.text or "{}", result, ignore_unknown_fields=True)
    rejected = result.partial_success.rejected_spans
    if rejected:
        raise MirrorWriteError(
            f"Databricks rejected {rejected} of {sent} spans for {prepared.target_trace_id}: "
            f"{result.partial_success.error_message}"
        )
    return sent


def write_trace(
    prepared: PreparedTrace,
    *,
    tracking_uri: str,
    target: UnityCatalog,
    checkpoint: "MirrorCheckpoint",
    only_span_ids: set[str] | None = None,
) -> int:
    """Write trace info (unless repairing) and spans; return the number of spans accepted."""
    from mlflow.tracing.client import TracingClient as MlflowTracingClient

    client = MlflowTracingClient(tracking_uri=tracking_uri)
    if only_span_ids is None:
        client.start_trace(prepared.info)
        checkpoint.record(prepared, "info_written")
    sent = _post_spans(client, tracking_uri, target, prepared, only_span_ids)
    checkpoint.record(prepared, "spans_written")
    return sent


def default_checkpoint_path() -> Path:
    state_home = os.environ.get("XDG_STATE_HOME") or str(
        Path.home() / ".local" / "state"
    )
    return Path(state_home) / "claudetracing" / "mirror-checkpoint.sqlite"


class MirrorCheckpoint:
    """SQLite progress per (workspace, target prefix, source trace ID), held by one run at a time."""

    def __init__(self, path: Path, *, workspace: str, target_prefix: str):
        self.path = Path(path)
        self.workspace = workspace
        self.target_prefix = target_prefix
        self._lock = self.path.with_name(self.path.name + ".lock")
        self._conn: sqlite3.Connection | None = None

    def __enter__(self) -> "MirrorCheckpoint":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self._lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise MirrorWriteError(
                f"Another mirror run holds {self._lock}. If none is running, delete that file."
            ) from None
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        self._conn = sqlite3.connect(self.path)
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS mirror_checkpoint ("
                " workspace TEXT, target_prefix TEXT, source_trace_id TEXT,"
                " target_trace_id TEXT, digest TEXT, phase TEXT, updated_ms INTEGER,"
                " PRIMARY KEY (workspace, target_prefix, source_trace_id))"
            )
        return self

    def __exit__(self, *exc) -> None:
        if self._conn is not None:
            self._conn.close()
        self._lock.unlink(missing_ok=True)

    def phase(self, prepared: PreparedTrace) -> str | None:
        """The recorded phase, only if it was recorded for this exact prepared content."""
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT digest, phase FROM mirror_checkpoint"
            " WHERE workspace=? AND target_prefix=? AND source_trace_id=?",
            (self.workspace, self.target_prefix, prepared.source_trace_id),
        ).fetchone()
        return row[1] if row and row[0] == prepared.digest else None

    def record(self, prepared: PreparedTrace, phase: str) -> None:
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO mirror_checkpoint VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    self.workspace,
                    self.target_prefix,
                    prepared.source_trace_id,
                    prepared.target_trace_id,
                    prepared.digest,
                    phase,
                    int(time.time() * 1000),
                ),
            )
