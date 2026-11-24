"""`traces mirror` end to end: real MLflow sources (SQLite) and JSONL into a fake UC workspace."""

import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.tracing.utils.otlp import _decode_otel_proto_anyvalue
import pytest
from typer.testing import CliRunner

from claudetracing.cli import app
from claudetracing.mirror import mirror_traces
from claudetracing.uc import UcBindingError

runner = CliRunner()
SERIALIZE_ERROR = "AttributeError(\"'Span' object has no attribute 'to_json'\")"
TARGET = "main.agents.linear"


def _attrs(span) -> dict:
    return {a.key: _decode_otel_proto_anyvalue(a.value) for a in span.attributes}


def _stub_row(otel_hex: str, span_ids: list[str], *, session: str = "sess-1") -> dict:
    """Shape of scratchpad mlflow_export rows whose spans failed to serialize."""
    names = ["claude_code_conversation", "llm", "tool_Bash"][: len(span_ids)]
    return {
        "info": {
            "trace_id": f"tr-{otel_hex}",
            "client_request_id": f"tr-{otel_hex}",
            "experiment_id": "1434",
            "request_time": 1773866596515,
            "execution_duration": 8138,
            "state": "OK",
            "tags": {
                "mlflow.user": "dev@example.com",
                "git.branch": "main",
                "git.commit_id": "abc123",
                "files.modified": "src/a.py",
                "tokens.cache_read": "50",
                "mlflow.artifactLocation": "dbfs:/databricks/mlflow-tracking/1434/x/artifacts",
            },
            "trace_metadata": {
                "mlflow.trace.session": session,
                "mlflow.trace.user": "dev@example.com",
                "mlflow.trace.tokenUsage": '{"input_tokens": 120, "output_tokens": 30}',
                "mlflow.trace_schema.version": "3",
            },
        },
        "request": '{"prompt": "Fix the bug"}',
        "response": "Fixed it.",
        "spans": [
            {"span_id": sid, "name": name, "_serialize_error": SERIALIZE_ERROR}
            for sid, name in zip(span_ids, names)
        ],
    }


def _write_jsonl(path: Path, rows: list) -> Path:
    path.write_text(
        "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _seed_sqlite_trace(uri: str, experiment: str, prompt: str) -> tuple[str, str]:
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else client.create_experiment(experiment)
    root = client.start_trace(
        "claude_code_conversation",
        span_type="AGENT",
        inputs={"prompt": prompt},
        experiment_id=exp_id,
        tags={"git.branch": "main"},
        start_time_ns=1_700_000_000_000_000_001,
    )
    tool = client.start_span(
        "tool_Edit",
        root.trace_id,
        root.span_id,
        span_type="TOOL",
        inputs={"file_path": "setup.py", "edits": [{"old": "a", "new": "b"}]},
        start_time_ns=1_700_000_000_100_000_002,
    )
    client.end_span(
        root.trace_id,
        tool.span_id,
        outputs={"result": "ok"},
        end_time_ns=1_700_000_000_500_000_003,
    )
    client.end_trace(
        root.trace_id,
        outputs={"response": "done"},
        end_time_ns=1_700_000_001_000_000_004,
    )
    mlflow.flush_trace_async_logging()
    return exp_id, root.trace_id


def test_stub_export_is_rejected_before_any_write(tmp_path: Path, fake_databricks):
    bundle = _write_jsonl(
        tmp_path / "traces.jsonl",
        [
            _stub_row(
                "a" * 32, ["00000000000000a1", "00000000000000a2", "00000000000000a3"]
            ),
            _stub_row("b" * 32, ["00000000000000b1", "00000000000000b2"]),
            '{"info": ',
        ],
    )
    for dry_run in (True, False):
        report = mirror_traces(
            from_jsonl=bundle, trace_location=TARGET, dry_run=dry_run
        )
        assert (report.traces_scanned, report.traces_invalid) == (3, 3)
        assert (report.spans_declared, report.spans_incomplete) == (5, 5)
        assert report.ok is False
        assert {d.line for d in report.diagnostics} == {1, 2, 3}
    assert fake_databricks.requests == []

    res = runner.invoke(
        app,
        [
            "mirror",
            "--from-jsonl",
            str(bundle),
            "--trace-location",
            TARGET,
            "--dry-run",
            "-f",
            "json",
        ],
    )
    assert res.exit_code == 1
    assert json.loads(res.stdout)["traces_invalid"] == 3


def test_reconstruct_stubs_writes_v4_info_and_otlp_then_rerun_is_idempotent(
    tmp_path: Path, fake_databricks
):
    root_id, llm_id, tool_id = (
        "00000000000000a1",
        "00000000000000a2",
        "00000000000000a3",
    )
    bundle = _write_jsonl(
        tmp_path / "traces.jsonl",
        [
            _stub_row("0" * 8 + "a" * 24, [root_id, llm_id, tool_id]),
            _stub_row(
                "b" * 32, ["00000000000000b1", "00000000000000b2"], session="sess-2"
            ),
        ],
    )
    args = [
        "mirror", "--from-jsonl", str(bundle), "--trace-location", TARGET,
        "--reconstruct-stubs", "--sql-warehouse-id", "wh-running",
        "--checkpoint", str(tmp_path / "cp.sqlite"), "-f", "json",
    ]  # fmt: skip
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    report = json.loads(res.stdout)
    assert (
        report["traces_verified"],
        report["spans_uploaded"],
        report["spans_reconstructed"],
    ) == (2, 5, 5)

    otel_hex = "0" * 8 + "a" * 24
    info = fake_databricks.trace_infos[otel_hex]
    assert info["trace_location"]["uc_table_prefix"]["table_prefix"] == "linear"
    assert info["tags"]["mlflow.user"] == "dev@example.com"
    assert info["tags"]["files.modified"] == "src/a.py"
    assert "mlflow.artifactLocation" not in info["tags"]
    assert info["tags"][
        "claudetracing.mirror.source.mlflow.artifactLocation"
    ].startswith("dbfs:")
    assert info["trace_metadata"]["mlflow.trace.session"] == "sess-1"
    assert info["trace_metadata"]["mlflow.trace_schema.version"] == "4"
    assert (
        info["trace_metadata"]["claudetracing.mirror.source_trace_id"]
        == f"tr-{otel_hex}"
    )

    first = fake_databricks.otlp_requests[0]
    assert first["table"] == f"{TARGET}_otel_spans"
    spans = first["spans"]
    assert [s.span_id.hex() for s in spans] == [
        llm_id,
        tool_id,
        root_id,
    ]  # root listed last
    assert all(s.parent_span_id.hex() == root_id for s in spans[:2])
    root_attrs = _attrs(spans[-1])
    assert root_attrs["session.id"] == "sess-1"
    assert root_attrs["user.id"] == "dev@example.com"
    assert root_attrs["mlflow.traceRequestId"] == f"trace:/{TARGET}/{otel_hex}"
    assert _attrs(spans[1])["mlflow.spanType"] == "TOOL"
    assert _attrs(spans[1])["claudetracing.mirror.reconstructed"] is True

    rerun = runner.invoke(app, args)
    assert rerun.exit_code == 0
    again = json.loads(rerun.stdout)
    assert (again["traces_already_present"], again["spans_uploaded"]) == (2, 0)
    assert len(fake_databricks.otlp_requests) == 2


def test_native_trace_json_round_trip_into_target_experiment(
    tmp_path: Path, fake_databricks
):
    uri = f"sqlite:///{tmp_path / 'src.db'}"
    _, trace_id = _seed_sqlite_trace(uri, "src", "Fix setup.py")
    source = MlflowClient(tracking_uri=uri).get_trace(trace_id)
    bundle = _write_jsonl(tmp_path / "native.jsonl", [source.to_json()])

    report = mirror_traces(
        from_jsonl=bundle,
        trace_location=TARGET,
        target_experiment="/Shared/linear-uc",
        tracking_uri="databricks",
        sql_warehouse_id="wh-running",
        checkpoint=tmp_path / "cp.sqlite",
    )
    assert report.ok and report.traces_verified == 1
    assert (
        fake_databricks.experiments[report.target_experiment_id]["name"]
        == "/Shared/linear-uc"
    )

    sent = {s.span_id.hex(): s for s in fake_databricks.otlp_requests[0]["spans"]}
    for span in source.data.spans:
        out = sent[span.span_id]
        assert out.name == span.name
        assert (out.parent_span_id.hex() or None) == span.parent_id
        assert (out.start_time_unix_nano, out.end_time_unix_nano) == (
            span.start_time_ns,
            span.end_time_ns,
        )
    tool = next(s for s in source.data.spans if s.name == "tool_Edit")
    assert _attrs(sent[tool.span_id])["mlflow.spanInputs"] == tool.inputs


def test_live_source_pages_and_never_creates_source(tmp_path: Path, fake_databricks):
    uri = f"sqlite:///{tmp_path / 'src.db'}"
    for prompt in ("one", "two", "three"):
        _seed_sqlite_trace(uri, "src", prompt)

    report = mirror_traces(
        source_experiment="src",
        source_tracking_uri=uri,
        tracking_uri="databricks",
        trace_location=TARGET,
        sql_warehouse_id="wh-running",
        page_size=2,
        checkpoint=tmp_path / "cp.sqlite",
    )
    assert (report.traces_scanned, report.traces_verified, report.spans_uploaded) == (
        3,
        3,
        6,
    )

    with pytest.raises(UcBindingError, match="does not exist"):
        mirror_traces(
            source_experiment="missing",
            source_tracking_uri=uri,
            tracking_uri="databricks",
            trace_location=TARGET,
            dry_run=True,
        )
    assert MlflowClient(tracking_uri=uri).get_experiment_by_name("missing") is None


def test_rehydrate_missing_recovers_spans_and_detects_divergence(
    tmp_path: Path, fake_databricks
):
    uri = f"sqlite:///{tmp_path / 'src.db'}"
    exp_id, trace_id = _seed_sqlite_trace(uri, "src", "Fix setup.py")
    source = MlflowClient(tracking_uri=uri).get_trace(trace_id)
    row = _stub_row(trace_id.removeprefix("tr-"), [])
    row["info"]["experiment_id"] = exp_id
    row["spans"] = [
        {"span_id": s.span_id, "name": s.name, "_serialize_error": SERIALIZE_ERROR}
        for s in source.data.spans
    ]
    bundle = _write_jsonl(tmp_path / "stubs.jsonl", [row])

    report = mirror_traces(
        from_jsonl=bundle,
        rehydrate_missing=True,
        source_tracking_uri=uri,
        tracking_uri="databricks",
        trace_location=TARGET,
        sql_warehouse_id="wh-running",
        checkpoint=tmp_path / "cp.sqlite",
    )
    assert (report.spans_recovered, report.traces_verified) == (2, 1)
    # Export-time tags from the bundle survive alongside the recovered spans.
    assert (
        fake_databricks.trace_infos[trace_id.removeprefix("tr-")]["tags"][
            "files.modified"
        ]
        == "src/a.py"
    )

    row["spans"][1]["name"] = "tool_Renamed"
    diverged = mirror_traces(
        from_jsonl=_write_jsonl(tmp_path / "diverged.jsonl", [row]),
        rehydrate_missing=True,
        source_tracking_uri=uri,
        tracking_uri="databricks",
        trace_location=TARGET,
        dry_run=True,
    )
    assert diverged.traces_invalid == 1
    assert "diverged" in diverged.diagnostics[0].message


def test_partial_otlp_rejection_is_unconfirmed(tmp_path: Path, fake_databricks):
    fake_databricks.reject_spans = 1
    bundle = _write_jsonl(
        tmp_path / "t.jsonl",
        [_stub_row("c" * 32, ["00000000000000c1", "00000000000000c2"])],
    )
    report = mirror_traces(
        from_jsonl=bundle,
        reconstruct_stubs=True,
        trace_location=TARGET,
        sql_warehouse_id="wh-running",
        checkpoint=tmp_path / "cp.sqlite",
    )
    assert (report.unconfirmed, report.traces_verified, report.ok) == (1, 0, False)
    assert "rejected 1 of 2 spans" in report.diagnostics[0].message


@pytest.mark.parametrize(
    "args",
    [
        ["--trace-location", TARGET],
        [
            "--trace-location",
            TARGET,
            "--source-experiment",
            "a",
            "--source-experiment-id",
            "1",
        ],
        ["--trace-location", "main.agents", "--source-experiment", "a"],
        ["--trace-location", TARGET, "--source-experiment", "a", "--reconstruct-stubs"],
    ],
)
def test_mirror_cli_argument_errors_exit_2(args):
    assert runner.invoke(app, ["mirror", *args]).exit_code == 2
