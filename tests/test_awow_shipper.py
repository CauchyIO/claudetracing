"""End to end: `traces init --endpoint` then the real hook and ship paths, over HTTP to the contract door."""

import json
from pathlib import Path

from awow_door import ENROLLMENT_TOKEN
from awow_fixtures import (
    SECRET_ASSIGNMENT,
    SECRET_TOKEN,
    claude_entry,
    claude_session,
    write_jsonl,
)
import pytest
from typer.testing import CliRunner

from claudetracing.awow.journal import Journal
from claudetracing.awow.registry import readers
from claudetracing.awow.readers.claude import session_ref
from claudetracing.awow.shipper import Shipper, trace_id_for
from claudetracing.awow.wire import ENVELOPE_CAP_BYTES, DoorClient
from claudetracing.cli import app

runner = CliRunner()
SPILL = (
    "\n".join(f"test_{i:04d} PASSED" for i in range(400))
    + f"\n{SECRET_ASSIGNMENT}\nall green\n"
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def _init(door, *extra: str):
    return runner.invoke(
        app,
        [
            "init",
            "--agent",
            "all",
            "--endpoint",
            door.endpoint,
            "--endpoint-token",
            ENROLLMENT_TOKEN,
            "--yes",
            *extra,
        ],
    )


def _hook(agent: str, payload: dict, *args: str):
    return runner.invoke(app, ["ship-hook", agent, *args], input=json.dumps(payload))


def _everything_shipped(door) -> str:
    """Every byte a reader of the door could see: previews, inline text and blob contents."""
    parts = []
    for stream in door.streams.values():
        for step in stream.steps:
            parts += [step.get("synopsis") or "", door.content(step) or ""]
    return "\n".join(parts)


def test_init_endpoint_alone_configures_awow_without_inventing_an_mlflow_server(
    project, awow_door
):
    result = _init(awow_door)
    assert result.exit_code == 0, result.output

    cfg = json.loads((project / ".claudetracing" / "endpoint.json").read_text())
    assert cfg == {
        "endpoint": awow_door.endpoint,
        "agents": ["claude", "codex", "copilot", "agy", "opencode", "pi", "gemini"],
    }
    local = project / ".claudetracing" / "endpoint.local.json"
    assert json.loads(local.read_text()) == {"token": ENROLLMENT_TOKEN}
    assert local.stat().st_mode & 0o777 == 0o600
    assert ".claudetracing/endpoint.local.json" in (project / ".gitignore").read_text()

    settings = json.loads((project / ".claude" / "settings.json").read_text())
    assert "env" not in settings, "no MLflow env without MLflow flags"
    commands = {
        e: [h["command"] for b in settings["hooks"][e] for h in b["hooks"]]
        for e in settings["hooks"]
    }
    assert "ship-hook claude --detach" in commands["Stop"][0]
    assert "ship-hook claude --detach" in commands["SubagentStop"][0]
    assert commands["SessionEnd"][0].endswith("traces ship-hook claude; fi")
    assert (
        'notify = ["traces", "codex-notify"]'
        in (project / ".codex" / "config.toml").read_text()
    )
    assert not (project / ".codex" / "mlflow-tracing.json").exists()
    assert (
        "ship-hook copilot"
        in (project / ".github" / "hooks" / "awow-traces.json").read_text()
    )
    assert (
        "ship-hook agy"
        in json.loads((project / ".agents" / "hooks.json").read_text())["awow-traces"][
            "Stop"
        ][0]["command"]
    )

    status = runner.invoke(app, ["status"])
    assert f"AWOW endpoint: {awow_door.endpoint}" in status.output
    assert "Token: from local file" in status.output

    rerun = _init(awow_door)  # idempotent: hooks are replaced, not stacked
    assert rerun.exit_code == 0
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    assert len(settings["hooks"]["Stop"]) == 1

    disabled = runner.invoke(app, ["disable"])
    assert "Disabled AWOW endpoint shipping." in disabled.output
    assert not (project / ".claudetracing").exists()
    assert "hooks" not in json.loads(
        (project / ".claude" / "settings.json").read_text()
    )
    codex_cfg = project / ".codex" / "config.toml"
    assert not codex_cfg.exists() or "notify" not in codex_cfg.read_text()


def test_endpoint_beside_mlflow_keeps_both(project, awow_door):
    result = _init(
        awow_door, "--tracking-uri", "http://localhost:5000", "--experiment-id", "7"
    )
    assert result.exit_code == 0, result.output
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    assert settings["env"]["MLFLOW_TRACKING_URI"] == "http://localhost:5000"
    assert "ship-hook claude" in settings["hooks"]["Stop"][0]["hooks"][0]["command"]
    assert (project / ".codex" / "mlflow-tracing.json").exists()
    assert (
        'notify = ["traces", "codex-notify"]'
        in (project / ".codex" / "config.toml").read_text()
    )


def test_claude_session_ships_scrubbed_with_spill_subagent_and_seal(
    project, awow_door, tmp_path
):
    assert _init(awow_door).exit_code == 0
    transcript = claude_session(tmp_path / "claude" / "projects", spill_text=SPILL)

    result = _hook(
        "claude",
        {
            "session_id": "sess-1",
            "transcript_path": str(transcript),
            "cwd": str(project),
            "hook_event_name": "SessionEnd",
        },
    )
    assert result.exit_code == 0, result.output

    main_id = trace_id_for("claude_code", "sess-1")
    child_id = trace_id_for("claude_code", "sess-1:a424aa9116ed40c97")
    steps = awow_door.stream(main_id).steps
    assert [(s["kind"], s["tool_name"]) for s in steps] == [
        ("user_prompt", None),
        ("thinking", None),
        ("tool_call", "Bash"),
        ("tool_call", "Agent"),
        ("tool_result", None),
        ("tool_result", None),
        ("system", None),
    ]
    # One API response split over three entries: its usage counts once.
    assert sum(s["input_tokens"] or 0 for s in steps) == 120
    assert sum(s["cache_read_tokens"] or 0 for s in steps) == 1000
    assert steps[1]["model"] == "claude-opus-5-5"

    bash = steps[4]
    assert (
        bash["tool_use_id"] == "toolu_bash"
        and bash["blob"]["blob_backend"] == "pg_blob"
    )
    full = awow_door.content(bash)
    # the spill, not the preview — preserved verbatim and flagged secret_bearing
    assert full.startswith("test_0000 PASSED") and full.endswith("all green\n")
    assert full == SPILL and bash["payload_class"] == "secret_bearing"
    assert "secret_assignment" in bash["attributes"]["credential_flags"]
    assert bash["attributes"]["spill"] == {
        "name": "bcss5lnfx.txt",
        "bytes": len(SPILL),
    }
    assert len(bash["synopsis"]) == 512 and bash["inline_text"] is None

    assert SECRET_TOKEN in steps[5]["inline_text"]
    assert steps[5]["payload_class"] == "secret_bearing"
    assert "api_token" in steps[5]["attributes"]["credential_flags"]

    child = awow_door.sessions[child_id]
    assert (child["parent_id"], child["root_id"], child["parent_step_seq"]) == (
        main_id,
        main_id,
        3,
    )
    assert child["subagent_role"] == "Explore"
    assert [s["kind"] for s in awow_door.stream(child_id).steps] == [
        "user_prompt",
        "assistant_message",
    ]
    assert awow_door.stream(main_id).sealed and awow_door.stream(child_id).sealed
    assert awow_door.sessions[main_id]["git_branch"] == "feat/x"


def test_each_hook_ships_only_new_records_and_reuses_blobs(
    project, awow_door, tmp_path
):
    assert _init(awow_door).exit_code == 0
    transcript = claude_session(tmp_path / "claude" / "projects", spill_text=SPILL)
    payload = {
        "session_id": "sess-1",
        "transcript_path": str(transcript),
        "cwd": str(project),
        "hook_event_name": "Stop",
    }
    assert _hook("claude", payload).exit_code == 0
    main_id = trace_id_for("claude_code", "sess-1")
    first = len(awow_door.stream(main_id).steps)
    blob_puts = sum(1 for m, p in awow_door.requests if m == "PUT")

    write_jsonl(
        transcript,
        [
            claude_entry("user", "u9", {"role": "user", "content": "again"}),
            claude_entry(
                "user",
                "u10",
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_x",
                            "content": SPILL,
                        }
                    ],
                },
            ),
        ],
    )
    result = _hook("claude", payload)
    assert result.exit_code == 0, result.output
    steps = awow_door.stream(main_id).steps
    assert [s["seq"] for s in steps] == list(range(first + 2))
    assert steps[first]["inline_text"] == "again"
    # The same scrubbed payload in the same tree is stored once.
    assert steps[first + 1]["blob"] == steps[4]["blob"]
    assert sum(1 for m, p in awow_door.requests if m == "PUT") == blob_puts
    assert "1 reused" in result.output


def test_presigned_blob_upload_never_carries_the_bearer_token(tmp_path, awow_door):
    awow_door.presigned = True
    transcript = claude_session(tmp_path / "projects", spill_text=SPILL)
    shipper = Shipper(
        DoorClient(awow_door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "j.sqlite"),
        readers(),
    )
    shipper.ship(session_ref(transcript))
    assert awow_door.s3_auth_headers and all(
        h is None for h in awow_door.s3_auth_headers
    )
    blob = awow_door.stream(trace_id_for("claude_code", "sess-1")).steps[4]["blob"]
    assert blob["blob_backend"] == "s3_cas" and blob["blob_uri"].startswith("s3://")


def test_batches_are_cut_under_the_envelope_cap(tmp_path, awow_door):
    prompts = [
        claude_entry(
            "user", f"u{i}", {"role": "user", "content": f"{i:05d} " + "y" * 1990}
        )
        for i in range(2500)
    ]
    transcript = write_jsonl(tmp_path / "projects" / "-p" / "big.jsonl", prompts)
    shipper = Shipper(
        DoorClient(awow_door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "j.sqlite"),
        readers(),
    )
    (report,) = shipper.ship(session_ref(transcript))
    assert report.batches >= 2 and report.steps == 2500
    assert max(awow_door.envelope_sizes) <= ENVELOPE_CAP_BYTES
    steps = awow_door.stream(trace_id_for("claude_code", "big")).steps
    assert [s["seq"] for s in steps] == list(range(2500))
    assert steps[-1]["inline_text"].startswith("02499 ")


def test_detached_hook_ships_from_a_background_process(project, awow_door, tmp_path):
    """What a Stop hook does: return at once, ship from `python -m claudetracing.cli ship`."""
    from claudetracing.awow.run import log_path, spawn_detached

    assert _init(awow_door).exit_code == 0
    transcript = claude_session(tmp_path / "claude" / "projects", spill_text=SPILL)
    proc = spawn_detached(
        ["--agent", "claude", "--path", str(transcript), "--project", str(project)],
        project,
    )
    assert proc.wait() == 0, log_path().read_text()
    assert len(awow_door.stream(trace_id_for("claude_code", "sess-1")).steps) == 7
    assert "claude_code sess-1" in log_path().read_text()


def test_ship_sweeps_the_projects_sessions_and_status_reports_the_journal(
    project, awow_door, tmp_path, monkeypatch
):
    import re

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
    assert _init(awow_door).exit_code == 0
    encoded = re.sub(r"[^A-Za-z0-9]", "-", str(project))
    write_jsonl(
        tmp_path / "claude-config" / "projects" / encoded / "swept.jsonl",
        [
            claude_entry(
                "user", "u", {"role": "user", "content": "hi"}, cwd=str(project / "sub")
            )
        ],
    )
    write_jsonl(  # another project's session in a sibling folder is not shipped
        tmp_path
        / "claude-config"
        / "projects"
        / (encoded + "-other")
        / "foreign.jsonl",
        [
            claude_entry(
                "user", "u", {"role": "user", "content": "no"}, cwd="/elsewhere"
            )
        ],
    )
    result = runner.invoke(app, ["ship", "--agent", "claude"])
    assert result.exit_code == 0, result.output
    assert (
        "claude_code swept" in result.output and "1 steps in 1 batches" in result.output
    )
    assert "foreign" not in result.output

    status = runner.invoke(app, ["status"])
    assert (
        "Journal: 1 streams, 0 sealed, 0 batches awaiting a receipt, 0 halted"
        in status.output
    )
