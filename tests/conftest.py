"""Shared pytest fixtures for claudetracing tests."""

from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from urllib.parse import parse_qs, unquote, urlparse

import pytest


@pytest.fixture(autouse=True)
def _isolate_test_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Ensure tests never leak env vars, touch ~/.codex or ~/.databrickscfg, or shell out to claude plugins."""
    snapshot = dict(os.environ)
    for key in list(os.environ):
        if key.startswith(("MLFLOW_", "DATABRICKS_", "COPILOT_", "CT_TEST_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    # Never let the Databricks SDK read the developer's real workspace profiles.
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(tmp_path / "no-databrickscfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setattr(
        "claudetracing.setup.ensure_claude_plugin", lambda *args, **kwargs: True
    )
    try:
        yield
    finally:
        for key in list(os.environ):
            if key not in snapshot:
                os.environ.pop(key, None)
        for key, val in snapshot.items():
            os.environ[key] = val


class FakeDatabricks:
    """Stateful in-process stand-in for the Databricks REST surface claudetracing touches.

    Speaks the real MLflow protos and OTLP protobuf, so the real MLflow client, Databricks SDK
    auth and encoders are exercised end to end. It is a fake at the network edge: it proves
    claudetracing honours the documented contracts, not that a live workspace accepts them.
    """

    def __init__(self) -> None:
        self.host = ""
        self.reset()

    def reset(self) -> None:
        self.experiments: dict[str, dict] = {}
        self.trace_infos: dict[str, dict] = {}  # otel hex -> TraceInfo proto JSON
        self.spans: dict[str, list] = {}  # otel hex -> [OTel proto Span]
        self.otlp_requests: list[dict] = []
        self.requests: list[tuple[str, str]] = []
        self.unknown: list[tuple[str, str]] = []
        self.search_requests: list[dict] = []
        self.batch_get_requests: list[dict] = []
        self.location_requests: list[dict] = []
        self.link_requests: list[str] = []
        self.warehouses = {"wh-running": "RUNNING", "wh-stopped": "STOPPED"}
        self.denied_warehouses: set[str] = set()
        self.fail_link: str | None = None
        self.reject_spans = 0
        self._next_id = 4242

    # ---- state helpers used by tests -------------------------------------------------
    def add_experiment(self, name: str, tags: dict[str, str] | None = None) -> str:
        exp_id = str(self._next_id)
        self._next_id += 1
        self.experiments[exp_id] = {"name": name, "tags": dict(tags or {})}
        return exp_id

    def link(self, exp_id: str, prefix: str) -> None:
        tags = self.experiments[exp_id]["tags"]
        tags["mlflow.experiment.databricksTraceDestinationPath"] = prefix
        tags["mlflow.experiment.databricksTraceSpanStorageTable"] = (
            f"{prefix}_otel_spans"
        )
        tags["mlflow.experiment.databricksTraceLogStorageTable"] = f"{prefix}_otel_logs"
        tags["mlflow.experiment.databricksTraceAnnotationsTable"] = (
            f"{prefix}_annotations"
        )

    def writes(self) -> list[tuple[str, str]]:
        return [r for r in self.requests if r[0] in ("POST", "PATCH")]

    # ---- protocol ------------------------------------------------------------------------
    def _experiment_json(self, exp_id: str) -> dict:
        exp = self.experiments[exp_id]
        return {
            "experiment_id": exp_id,
            "name": exp["name"],
            "artifact_location": f"dbfs:/databricks/mlflow-tracking/{exp_id}",
            "lifecycle_stage": "active",
            "tags": [{"key": k, "value": v} for k, v in exp["tags"].items()],
        }

    def handle(
        self, method: str, path: str, query: dict, body: bytes, headers
    ) -> tuple[int, str, bytes]:
        from google.protobuf import json_format
        from mlflow.protos import databricks_tracing_pb2 as pb
        from mlflow.utils.proto_json_utils import message_to_json
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceRequest,
            ExportTraceServiceResponse,
        )

        self.requests.append((method, path))
        params = {k: v[0] if len(v) == 1 else v for k, v in query.items()}
        data = (
            json.loads(body)
            if body and "protobuf" not in headers.get("Content-Type", "")
            else {}
        )
        params.update(data)

        def ok(payload: dict) -> tuple[int, str, bytes]:
            return 200, "application/json", json.dumps(payload).encode()

        def err(status: int, code: str, message: str) -> tuple[int, str, bytes]:
            return (
                status,
                "application/json",
                json.dumps({"error_code": code, "message": message}).encode(),
            )

        if path == "/api/2.0/mlflow/experiments/get-by-name":
            for exp_id, exp in self.experiments.items():
                if exp["name"] == params.get("experiment_name"):
                    return ok({"experiment": self._experiment_json(exp_id)})
            return err(404, "RESOURCE_DOES_NOT_EXIST", "no such experiment")
        if path == "/api/2.0/mlflow/experiments/get":
            exp_id = str(params.get("experiment_id"))
            if exp_id not in self.experiments:
                return err(
                    404, "RESOURCE_DOES_NOT_EXIST", f"experiment {exp_id} not found"
                )
            return ok({"experiment": self._experiment_json(exp_id)})
        if path == "/api/2.0/mlflow/experiments/create":
            if any(e["name"] == params["name"] for e in self.experiments.values()):
                return err(400, "RESOURCE_ALREADY_EXISTS", "exists")
            return ok({"experiment_id": self.add_experiment(params["name"])})
        if path == "/api/5.0/mlflow/tracing/locations" and method == "POST":
            self.location_requests.append(params)
            loc = params["uc_table_prefix"]
            prefix = f"{loc['catalog_name']}.{loc['schema_name']}.{loc['table_prefix']}"
            return ok(
                {
                    "uc_table_prefix": {
                        **loc,
                        "spans_table_name": f"{prefix}_otel_spans",
                        "logs_table_name": f"{prefix}_otel_logs",
                        "annotations_table_name": f"{prefix}_annotations",
                    }
                }
            )
        if path.endswith("/trace-location:link"):
            exp_id = path.split("/")[-2]
            self.link_requests.append(exp_id)
            if self.fail_link:
                return err(400, "INVALID_PARAMETER_VALUE", self.fail_link)
            loc = params["uc_table_prefix"]
            self.link(
                exp_id,
                f"{loc['catalog_name']}.{loc['schema_name']}.{loc['table_prefix']}",
            )
            return ok({})
        if path.startswith("/api/4.0/mlflow/traces/") and path.endswith("/info"):
            otel_hex = path.split("/")[-2]
            self.trace_infos[otel_hex] = params
            return ok(params)
        if path == "/api/2.0/otel/v1/traces":
            request = ExportTraceServiceRequest()
            request.ParseFromString(body)
            spans = [
                s
                for rs in request.resource_spans
                for ss in rs.scope_spans
                for s in ss.spans
            ]
            self.otlp_requests.append(
                {"table": headers.get("X-Databricks-UC-Table-Name"), "spans": spans}
            )
            accepted = (
                spans[: len(spans) - self.reject_spans] if self.reject_spans else spans
            )
            for span in accepted:
                self.spans.setdefault(span.trace_id.hex(), []).append(span)
            # Databricks answers OTLP/HTTP in JSON; MLflow's own log_spans rejects other bodies.
            if not self.reject_spans:
                return 200, "application/json", b""
            response = ExportTraceServiceResponse()
            response.partial_success.rejected_spans = self.reject_spans
            response.partial_success.error_message = "rejected by test"
            return 200, "application/json", json_format.MessageToJson(response).encode()
        if path.endswith("/batchGet"):
            self.batch_get_requests.append(params)
            ids = params.get("trace_ids", [])
            ids = [ids] if isinstance(ids, str) else ids
            traces = []
            for tid in ids:
                if tid in self.trace_infos:
                    info = pb.TraceInfo()
                    from mlflow.utils.proto_json_utils import parse_dict

                    parse_dict(self.trace_infos[tid], info)
                    traces.append(
                        pb.Trace(trace_info=info, spans=self.spans.get(tid, []))
                    )
            return (
                200,
                "application/json",
                message_to_json(pb.BatchGetTraces.Response(traces=traces)).encode(),
            )
        if path == "/api/4.0/mlflow/traces/search-long-running":
            self.search_requests.append(params)
            wanted = []
            for loc in params.get("locations", []):
                if p := loc.get("uc_table_prefix"):
                    wanted.append(
                        f"{p['catalog_name']}.{p['schema_name']}.{p['table_prefix']}"
                    )
            infos = [
                info
                for info in self.trace_infos.values()
                if (p := info["trace_location"].get("uc_table_prefix"))
                and f"{p['catalog_name']}.{p['schema_name']}.{p['table_prefix']}"
                in wanted
            ]
            return ok(
                {"name": "op-1", "done": True, "response": {"trace_infos": infos}}
            )
        if path.startswith("/api/2.0/sql/warehouses"):
            parts = path.rstrip("/").split("/")
            if parts[-1] == "warehouses":
                return ok(
                    {
                        "warehouses": [
                            {"id": w, "name": w, "state": s}
                            for w, s in self.warehouses.items()
                        ]
                    }
                )
            wh = parts[-1]
            if wh in self.denied_warehouses:
                return err(403, "PERMISSION_DENIED", f"no CAN USE on {wh}")
            if wh not in self.warehouses:
                return err(404, "RESOURCE_DOES_NOT_EXIST", f"warehouse {wh} not found")
            return ok({"id": wh, "name": wh, "state": "RUNNING"})
        self.unknown.append((method, path))
        return err(404, "ENDPOINT_NOT_FOUND", f"{method} {path} is not faked")


def _handler_for(fake: FakeDatabricks):
    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            status, ctype, payload = fake.handle(
                self.command,
                unquote(parsed.path),
                parse_qs(parsed.query),
                body,
                self.headers,
            )
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_PATCH = do_DELETE = _serve

        def log_message(self, format, *args) -> None:  # keep test output quiet
            return

    return Handler


@pytest.fixture(scope="session")
def _fake_databricks_server(tmp_path_factory) -> Iterator[tuple[FakeDatabricks, Path]]:
    fake = FakeDatabricks()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(fake))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.host = f"http://127.0.0.1:{server.server_port}"
    cfg = tmp_path_factory.mktemp("databricks") / "databrickscfg"
    cfg.write_text(
        f"[DEFAULT]\nhost = {fake.host}\ntoken = dapi-test\n\n"
        f"[work]\nhost = {fake.host}\ntoken = dapi-test\n",
        encoding="utf-8",
    )
    yield fake, cfg
    server.shutdown()


@pytest.fixture
def fake_databricks(_fake_databricks_server, monkeypatch) -> Iterator[FakeDatabricks]:
    """A fresh fake workspace reachable as `databricks` and `databricks://work`."""
    import mlflow
    from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION

    fake, cfg = _fake_databricks_server
    fake.reset()
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(cfg))
    # Keep MLflow's read-after-write retries short against an in-process server.
    monkeypatch.setenv("MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS", "0.05")
    yield fake
    _MLFLOW_TRACE_USER_DESTINATION.set(None)
    mlflow.set_tracking_uri(None)


@pytest.fixture(scope="session")
def _awow_door_server():
    from awow_door import start_door

    door, server = start_door()
    yield door
    server.shutdown()


@pytest.fixture
def awow_door(_awow_door_server):
    """A fresh in-process AWOW v2 door (see tests/awow_door.py for what it does and does not prove)."""
    _awow_door_server.reset()
    return _awow_door_server
