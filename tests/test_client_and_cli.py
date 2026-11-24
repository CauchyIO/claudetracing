"""End-to-end tests for TracingClient, formatters, models, and CLI commands."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import mlflow
from mlflow import MlflowClient
from typer.testing import CliRunner

from claudetracing import __version__
from claudetracing.cli import app
from claudetracing.client import TracingClient
from claudetracing.formatters import (
    format_for_context,
    format_tool_usage,
    format_traces_json,
    format_traces_summary,
)

runner = CliRunner()


def _seed_trace(tracking_uri: str, experiment_name: str) -> tuple[str, str]:
    """Create an experiment and a sample AGENT + TOOL trace in SQLite."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment_name)
    exp_id = exp.experiment_id if exp else client.create_experiment(experiment_name)

    root = client.start_trace(
        "claude_code_conversation",
        span_type="AGENT",
        inputs={"prompt": "Fix the bug in setup.py"},
        experiment_id=exp_id,
        tags={"mlflow.source.git.branch": "main"},
        start_time_ns=1_700_000_000_000_000_000,
    )
    tool_span = client.start_span(
        "tool_Edit",
        root.trace_id,
        root.span_id,
        span_type="TOOL",
        inputs={"file_path": "setup.py"},
        start_time_ns=1_700_000_000_100_000_000,
    )
    client.end_span(
        root.trace_id,
        tool_span.span_id,
        outputs={"result": "Updated file"},
        status="OK",
        end_time_ns=1_700_000_000_500_000_000,
    )
    client.end_trace(
        root.trace_id,
        outputs={"response": "Fixed setup.py", "status": "completed"},
        status="OK",
        end_time_ns=1_700_000_001_000_000_000,
    )
    mlflow.flush_trace_async_logging()
    return exp_id, root.trace_id


def test_tracing_client_and_formatters_roundtrip(tmp_path: Path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    for key in list(os.environ):
        if key.startswith(("MLFLOW_", "DATABRICKS_")):
            monkeypatch.delenv(key, raising=False)

    exp_id, trace_id = _seed_trace(uri, "client-test-exp")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "client-test-exp")

    tc = TracingClient()
    exps = tc.list_experiments()
    assert any(e["name"] == "client-test-exp" and e["id"] == exp_id for e in exps)

    traces = tc.search_traces()
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.trace_id == trace_id
    assert trace.get_tool_calls() == ["tool_Edit"]

    fetched = tc.get_trace(trace_id)
    assert fetched is not None
    assert fetched.info.trace_id == trace_id

    summary_out = format_traces_summary(traces)
    assert trace_id in summary_out
    assert "tool_Edit" in summary_out

    json_out = json.loads(format_traces_json(traces))
    assert json_out[0]["info"]["trace_id"] == trace_id

    context_out = format_for_context(traces)
    assert "Previous Session Traces (1 total)" in context_out
    assert "tool_Edit" in context_out

    tools_out = format_tool_usage(traces)
    assert "tool_Edit: 1" in tools_out


def test_cli_init_status_list_search_and_disable(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    for key in list(os.environ):
        if key.startswith(("MLFLOW_", "DATABRICKS_")):
            monkeypatch.delenv(key, raising=False)

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    exp_id, trace_id = _seed_trace(uri, "cli-exp")

    with patch("claudetracing.setup.resolve_experiment", return_value=(True, exp_id)):
        res_init = runner.invoke(
            app,
            [
                "init",
                "--agent",
                "all",
                "--tracking-uri",
                "http://localhost:5000",
                "--experiment",
                "cli-exp",
                "--yes",
            ],
        )
    assert res_init.exit_code == 0

    res_status = runner.invoke(app, ["status"])
    assert res_status.exit_code == 0
    assert "Claude Code: enabled" in res_status.stdout
    assert "Codex: enabled" in res_status.stdout
    assert "GitHub Copilot: enabled" in res_status.stdout
    assert "Antigravity (agy): enabled" in res_status.stdout

    # Point env at the seeded SQLite DB to test CLI list and search
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    res_list = runner.invoke(app, ["list"])
    assert res_list.exit_code == 0
    assert "cli-exp" in res_list.stdout

    res_search = runner.invoke(app, ["search", "-f", "summary"])
    assert res_search.exit_code == 0
    assert trace_id in res_search.stdout

    res_search_id = runner.invoke(
        app, ["search", "--trace-id", trace_id, "-f", "tools"]
    )
    assert res_search_id.exit_code == 0
    assert "tool_Edit: 1" in res_search_id.stdout

    res_disable = runner.invoke(app, ["disable"])
    assert res_disable.exit_code == 0
    assert "Disabled Claude Code tracing." in res_disable.stdout
    assert "Disabled Codex tracing." in res_disable.stdout
    assert "Disabled GitHub Copilot tracing." in res_disable.stdout
    assert "Disabled Antigravity (agy) tracing." in res_disable.stdout

    expected_version = f"claudetracing {__version__}"

    res_ver_flag = runner.invoke(app, ["--version"])
    assert res_ver_flag.exit_code == 0
    assert expected_version in res_ver_flag.stdout

    res_ver_cmd = runner.invoke(app, ["version"])
    assert res_ver_cmd.exit_code == 0
    assert expected_version in res_ver_cmd.stdout


def test_search_invalid_format_exits_nonzero(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    res = runner.invoke(app, ["search", "-f", "invalid_fmt"])
    assert res.exit_code != 0


def test_search_since_trailing_z(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    _seed_trace(uri, "z-test-exp")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "z-test-exp")

    res = runner.invoke(
        app,
        ["search", "--since", "2026-10-15T00:00:00Z", "-e", "z-test-exp"],
    )
    assert res.exit_code == 0


UC = "main.agents.linear"


def _seed_uc_trace(tmp_path: Path) -> str:
    """Put one V4 trace into the fake workspace through the real mirror writer."""
    from claudetracing.mirror import mirror_traces

    otel_hex = "d" * 32
    row = {
        "info": {
            "trace_id": f"tr-{otel_hex}",
            "experiment_id": "1",
            "request_time": 1773866596515,
            "execution_duration": 10,
            "state": "OK",
            "tags": {"mlflow.user": "dev@example.com"},
            "trace_metadata": {"mlflow.trace.session": "s-1"},
        },
        "request": "hi",
        "response": "ok",
        "spans": [
            {
                "span_id": "00000000000000d1",
                "name": "claude_code_conversation",
                "_serialize_error": "x",
            },
            {
                "span_id": "00000000000000d2",
                "name": "tool_Read",
                "_serialize_error": "x",
            },
        ],
    }
    bundle = tmp_path / "seed.jsonl"
    bundle.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = mirror_traces(
        from_jsonl=bundle,
        reconstruct_stubs=True,
        trace_location=UC,
        tracking_uri="databricks",
        sql_warehouse_id="wh-running",
        checkpoint=tmp_path / "cp.sqlite",
    )
    assert report.traces_verified == 1
    return otel_hex


def test_uc_search_explicit_implicit_and_direct_get(
    tmp_path: Path, monkeypatch, fake_databricks
):
    import pytest

    monkeypatch.chdir(tmp_path)
    otel_hex = _seed_uc_trace(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")

    res = runner.invoke(
        app,
        [
            "search",
            "--trace-location",
            UC,
            "--sql-warehouse-id",
            "wh-running",
            "-f",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    (trace,) = json.loads(res.stdout)
    assert trace["info"]["trace_id"] == f"trace:/{UC}/{otel_hex}"
    assert (trace["info"]["trace_location"], trace["info"]["experiment_id"]) == (
        UC,
        None,
    )
    assert trace["info"]["trace_metadata"]["mlflow.trace.session"] == "s-1"
    assert "tool_Read" in [s["name"] for s in trace["spans"]]
    request = fake_databricks.search_requests[-1]
    assert request["locations"][0]["uc_table_prefix"]["table_prefix"] == "linear"
    assert request["sql_warehouse_id"] == "wh-running"
    assert fake_databricks.batch_get_requests[-1]["sql_warehouse_id"] == "wh-running"
    assert (
        "MLFLOW_TRACING_SQL_WAREHOUSE_ID" not in os.environ
    )  # bound only for the call

    # Implicit: the configured location wins over the ambient experiment.
    monkeypatch.setenv("MLFLOW_TRACE_LOCATION", UC)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "999")
    monkeypatch.setenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID", "wh-running")
    client = TracingClient()
    assert len(client.search_traces_by_time(hours=24)) == 1
    assert fake_databricks.search_requests[-1]["filter"].startswith(
        "trace.timestamp_ms >= "
    )
    assert fake_databricks.search_requests[-1]["order_by"] == ["timestamp_ms DESC"]
    assert client.get_trace(otel_hex).info.trace_id == f"trace:/{UC}/{otel_hex}"

    with pytest.raises(ValueError, match="belongs to"):
        client.get_trace(f"trace:/{UC}/{otel_hex}", trace_location="main.agents.other")
    with pytest.raises(ValueError, match="not both"):
        client.search_traces(experiment_id="1", trace_location=UC)
    assert (
        runner.invoke(app, ["search", "--trace-location", UC, "-e", "x"]).exit_code == 2
    )


def test_two_part_configured_location_resolves_the_experiment_binding(
    monkeypatch, fake_databricks
):
    import pytest

    linked = fake_databricks.add_experiment("/Shared/linked")
    fake_databricks.link(linked, f"main.agents.{linked}")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")
    monkeypatch.setenv("MLFLOW_TRACE_LOCATION", "main.agents")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", linked)
    assert TracingClient().resolve_locations() == [f"main.agents.{linked}"]

    unlinked = fake_databricks.add_experiment("/Shared/unlinked")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", unlinked)
    with pytest.raises(ValueError, match="traces init"):
        TracingClient().resolve_locations()
    # An explicit experiment still searches that experiment.
    assert TracingClient().resolve_locations(experiment_id=unlinked) == [unlinked]
    # A schema-wide historical search is only ever explicit.
    assert TracingClient(trace_location="main.agents").resolve_locations() == [
        "main.agents"
    ]
