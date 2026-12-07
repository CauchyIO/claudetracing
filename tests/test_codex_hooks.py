"""Codex lifecycle hooks (``$CODEX_HOME/hooks.json``) and subagent correlation, against cli 0.174.0.

Hook stdin payloads carry exactly the keys of openai/codex ``rust-v0.174.0``
``codex-rs/hooks/schema/generated/<event>.command.input.schema.json``; ``SubagentStop`` follows that
release's ``core/src/hook_runtime.rs`` (``transcript_path`` is the parent's rollout,
``agent_transcript_path`` the child's, ``session_id`` the root thread). Rollout and thread-index shapes
follow cli 0.174.0 data read on 2026-12-07 (see ``awow_fixtures``).

``test_installed_hooks_match_codex_app_server`` is the real-contact witness: it asks the installed
``codex`` binary (``app-server`` ``hooks/list``, no login needed) for the keys, hashes and trust status of
what ``traces init`` installed. It skips where no ``codex`` is on PATH (CI).
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from awow_door import ENROLLMENT_TOKEN
from awow_fixtures import codex_line, codex_rollout, codex_state_db, write_jsonl
import pytest
import tomlkit

from claudetracing.awow.endpoint import (
    CODEX_HOOK_EVENTS,
    codex_hook_handlers,
    codex_hook_lines,
    configure_endpoint,
    owns_codex_hook,
)
from claudetracing.awow.run import run_ship_hook
from claudetracing.awow.shipper import trace_id_for
from claudetracing.codex import (
    codex_hook_states,
    codex_home,
    codex_hooks_path,
    install_codex_hooks,
)

ROOT = "01a25300-0000-7000-8000-000000000001"
CHILD = "01a25300-0000-7000-8000-000000000002"
REVIEW = "01a25300-0000-7000-8000-000000000003"
OTHER_ROOT = "01a25300-0000-7000-8000-000000000004"
OTHER_REVIEW = "01a25300-0000-7000-8000-000000000005"
SPAWN_CALL = "call_spawn_probe"
T0 = 1796700000000  # created_at_ms of the root thread


def _meta(thread: str, cwd: Path, **extra) -> dict:
    return {
        "session_id": extra.pop("session_id", thread),
        "id": thread,
        "timestamp": "2026-12-07T20:28:11.000Z",
        "cwd": str(cwd),
        "originator": "codex_exec",
        "cli_version": "0.174.0",
        "source": "exec",
        "thread_source": "user",
        "model_provider": "openai",
        "history_mode": "paginated",
        "git": {
            "commit_hash": "5ca1ab1e0000000000000000000000000000c0de",
            "branch": "feat/hooks",
            "repository_url": "https://github.com/acme/app.git",
        },
        **extra,
    }


def _message(role: str, text: str, ordinal: int) -> dict:
    kind = "input_text" if role == "user" else "output_text"
    return codex_line(
        "response_item",
        {"type": "message", "role": role, "content": [{"type": kind, "text": text}]},
        ordinal,
    )


@pytest.fixture
def tree(tmp_path: Path) -> dict:
    """A root exec thread that spawned a child, a guardian reviewer of the root, and an unrelated root
    with its own reviewer in the same working directory; plus Codex's thread index for all five."""
    project = tmp_path / "proj"
    project.mkdir()
    sessions = codex_home() / "sessions"
    spawn_source = {
        "subagent": {
            "thread_spawn": {
                "parent_thread_id": ROOT,
                "depth": 1,
                "agent_path": "/root/probe",
                "agent_nickname": "Bohr",
                "agent_role": None,
            }
        }
    }
    guardian = {"subagent": {"other": "guardian"}}
    root = codex_rollout(
        sessions,
        ROOT,
        [
            codex_line("session_meta", _meta(ROOT, project), 0),
            codex_line("turn_context", {"turn_id": "t1", "model": "gpt-6.2-astra"}, 1),
            _message("user", "probe the cluster", 2),
            codex_line(
                "response_item",
                {
                    "type": "function_call",
                    "name": "spawn_agent",
                    "arguments": json.dumps({"message": "probe", "task_name": "probe"}),
                    "call_id": SPAWN_CALL,
                },
                3,
            ),
            codex_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "SubAgentActivity",
                        "model": "gpt-6.2-astra",
                        "reasoning_effort": "low",
                        "id": SPAWN_CALL,
                        "kind": "started",
                        "agent_thread_id": CHILD,
                        "agent_path": "/root/probe",
                    },
                },
                4,
            ),
            codex_line("world_state", {"type": "world_state"}, 5),
        ],
    )
    child = codex_rollout(
        sessions,
        CHILD,
        [
            codex_line(
                "session_meta",
                _meta(
                    CHILD,
                    project,
                    session_id=ROOT,
                    parent_thread_id=ROOT,
                    source=spawn_source,
                    thread_source="subagent",
                    agent_nickname="Bohr",
                    agent_path="/root/probe",
                    subagent_history_start_ordinal=1,
                ),
                0,
            ),
            _message("user", "probe", 1),
        ],
    )
    review = codex_rollout(
        sessions,
        REVIEW,
        [
            codex_line(
                "session_meta",
                _meta(
                    REVIEW,
                    project,
                    session_id=ROOT,
                    parent_thread_id=ROOT,
                    source=guardian,
                    thread_source="guardian_review",
                ),
                0,
            ),
            _message("assistant", '{"outcome": "allow"}', 1),
        ],
    )
    other = codex_rollout(
        sessions,
        OTHER_ROOT,
        [codex_line("session_meta", _meta(OTHER_ROOT, project), 0)],
    )
    other_review = codex_rollout(
        sessions,
        OTHER_REVIEW,
        [
            codex_line(
                "session_meta",
                _meta(
                    OTHER_REVIEW,
                    project,
                    session_id=OTHER_ROOT,
                    parent_thread_id=OTHER_ROOT,
                    source=guardian,
                    thread_source="guardian_review",
                ),
                0,
            )
        ],
    )
    compact = lambda v: json.dumps(v, separators=(",", ":"))  # noqa: E731
    codex_state_db(
        codex_home(),
        [
            (ROOT, root, "exec", str(project), T0),
            (CHILD, child, compact(spawn_source), str(project), T0 + 1000),
            (REVIEW, review, compact(guardian), str(project), T0 + 2000),
            (OTHER_ROOT, other, "exec", str(project), T0 + 3000),
            (OTHER_REVIEW, other_review, compact(guardian), str(project), T0 + 4000),
        ],
        [(ROOT, CHILD)],
    )
    return {"project": project, "root": root, "child": child, "review": review}


def _configure(project: Path, door) -> None:
    configure_endpoint(
        project, endpoint=door.endpoint, agents=("codex",), token=ENROLLMENT_TOKEN
    )


def _hook(event: str, transcript: Path | None, cwd: Path, **extra) -> dict:
    """A stdin payload with the keys the ``rust-v0.174.0`` command input schema requires."""
    payload = {
        "session_id": ROOT,
        "hook_event_name": event,
        "cwd": str(cwd),
        "transcript_path": str(transcript) if transcript else None,
    }
    if event == "SessionEnd":
        return {**payload, "reason": "other", **extra}
    payload |= {"model": "gpt-6.2-astra", "permission_mode": "bypassPermissions"}
    if event == "SessionStart":
        return {**payload, "source": "startup", **extra}
    payload |= {
        "turn_id": "t1",
        "stop_hook_active": False,
        "last_assistant_message": "done",
    }
    return {**payload, **extra}


def test_stop_follows_a_child_after_its_announcement_shipped_and_session_end_seals(
    awow_door, tree
):
    project, root = tree["project"], tree["root"]
    _configure(project, awow_door)
    rid, cid, gid = (trace_id_for("codex", t) for t in (ROOT, CHILD, REVIEW))

    reports = run_ship_hook("codex", _hook("SessionStart", root, project), detach=False)
    assert [r.native_key for r in reports] == [ROOT, CHILD, REVIEW]
    sessions = awow_door.sessions
    spawn = next(
        s for s in awow_door.stream(rid).steps if s["tool_name"] == "spawn_agent"
    )
    assert (
        sessions[cid]["parent_id"],
        sessions[cid]["parent_step_seq"],
        sessions[cid]["subagent_role"],
    ) == (rid, spawn["seq"], "default")
    # The reviewer is named only by its own session_meta; the other root's reviewer is not ours.
    assert (sessions[gid]["parent_id"], sessions[gid]["subagent_role"]) == (
        rid,
        "guardian",
    )
    assert trace_id_for("codex", OTHER_REVIEW) not in sessions
    meta_step = awow_door.stream(cid).steps[0]
    assert meta_step["attributes"]["session_id"] == ROOT  # the root of the tree

    # The child keeps working after the root's announcement shipped; the root file does not change.
    write_jsonl(tree["child"], [_message("assistant", "cluster is healthy", 2)])
    run_ship_hook("codex", _hook("Stop", root, project), detach=False)
    assert awow_door.stream(cid).steps[-1]["inline_text"] == "cluster is healthy"

    run_ship_hook("codex", _hook("SessionEnd", root, project), detach=False)
    assert awow_door.stream(rid).sealed and awow_door.stream(cid).sealed


def test_subagent_stop_ships_the_parent_then_the_child_it_names(
    awow_door, tree, tmp_path
):
    """No thread index and no announcement in the parent yet: the payload alone links the child."""
    project = tree["project"]
    (codex_home() / "state_5.sqlite").unlink()
    lines = tree["root"].read_text(encoding="utf-8").splitlines(keepends=True)
    tree["root"].write_text("".join(lines[:3]), encoding="utf-8")
    _configure(project, awow_door)

    payload = _hook(
        "SubagentStop",
        tree["root"],
        project,
        agent_id=CHILD,
        agent_type="default",
        agent_transcript_path=str(tree["child"]),
    )
    reports = run_ship_hook("codex", payload, detach=False)
    assert [r.native_key for r in reports] == [ROOT, CHILD]
    child = awow_door.sessions[trace_id_for("codex", CHILD)]
    assert (child["parent_id"], child["root_id"]) == (
        trace_id_for("codex", ROOT),
        trace_id_for("codex", ROOT),
    )


def test_registration_carries_codex_provenance_from_session_meta(awow_door, tree):
    _configure(tree["project"], awow_door)
    run_ship_hook("codex", _hook("Stop", tree["root"], tree["project"]), detach=False)
    session = awow_door.sessions[trace_id_for("codex", ROOT)]
    assert {k: session[k] for k in ("cwd", "repo_url", "git_branch", "git_sha")} == {
        "cwd": str(tree["project"]),
        "repo_url": "https://github.com/acme/app.git",
        "git_branch": "feat/hooks",
        "git_sha": "5ca1ab1e0000000000000000000000000000c0de",
    }


def _ship_hook_cli(payload: dict, cwd: Path) -> subprocess.CompletedProcess:
    """The command Codex runs, with the payload on stdin (Codex reads stdout as hook output)."""
    return subprocess.run(
        [sys.executable, "-m", "claudetracing.cli", "ship-hook", "codex"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=cwd,
        env=dict(os.environ),
        check=False,
    )


def test_ship_hook_cli_prints_nothing_on_stdout_and_skips_unconfigured_projects(
    awow_door, tree, tmp_path
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    skipped = _ship_hook_cli(_hook("Stop", tree["root"], elsewhere), elsewhere)
    assert (skipped.returncode, skipped.stdout) == (0, "")
    assert not awow_door.sessions

    # A user-level hook fires in subdirectories too; the project is the nearest endpoint config.
    _configure(tree["project"], awow_door)
    nested = tree["project"] / "src" / "pkg"
    nested.mkdir(parents=True)
    shipped = _ship_hook_cli(_hook("Stop", tree["root"], nested), nested)
    assert (shipped.returncode, shipped.stdout) == (0, ""), shipped.stderr
    assert trace_id_for("codex", ROOT) in awow_door.sessions


def test_init_installs_hooks_in_place_beside_foreign_ones(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    foreign = {
        "hooks": {
            "SessionStart": [
                {"hooks": [{"type": "command", "command": "rex session", "timeout": 5}]}
            ],
            "Stop": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": "'/opt/awow/traces-hook.sh' ship-hook codex --detach",
                            "timeout": 30,
                        }
                    ]
                }
            ],
        }
    }
    path = codex_hooks_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(foreign), encoding="utf-8")

    written = configure_endpoint(
        project, endpoint="http://127.0.0.1:1", agents=("codex",), token="t"
    )
    assert path in written
    doc = json.loads(path.read_text(encoding="utf-8"))
    for event, groups in foreign["hooks"].items():
        assert doc["hooks"][event][0] == groups[0]  # foreign hooks keep their place
    keys = [s.key for s in codex_hook_states(owns_codex_hook)]
    assert keys == [
        f"{path}:session_start:1:0",
        f"{path}:stop:1:0",
        f"{path}:subagent_stop:0:0",
        f"{path}:session_end:0:0",
    ]
    assert doc["hooks"]["SessionEnd"][0]["hooks"][0]["timeout"] == 3

    # Rerunning init changes nothing, so no approval is lost.
    before = path.read_text(encoding="utf-8")
    assert install_codex_hooks(codex_hook_handlers(), owns_codex_hook) == (path, False)
    configure_endpoint(
        project, endpoint="http://127.0.0.1:1", agents=("codex",), token="t"
    )
    assert path.read_text(encoding="utf-8") == before

    # Approval is Codex's: claudetracing reads it and reports what still needs it.
    states = {s.event: s for s in codex_hook_states(owns_codex_hook)}
    assert {s.trust for s in states.values()} == {"untrusted"}
    config = codex_home() / "config.toml"
    doc_cfg = (
        tomlkit.parse(config.read_text(encoding="utf-8"))
        if config.exists()
        else tomlkit.document()
    )
    doc_cfg["hooks"] = {
        "state": {
            states["Stop"].key: {"trusted_hash": states["Stop"].current_hash},
            states["SessionStart"].key: {"trusted_hash": "sha256:" + "0" * 64},
        }
    }
    config.write_text(tomlkit.dumps(doc_cfg), encoding="utf-8")
    after = {s.event: s.trust for s in codex_hook_states(owns_codex_hook)}
    assert after == {
        "SessionStart": "modified",
        "Stop": "trusted",
        "SubagentStop": "untrusted",
        "SessionEnd": "untrusted",
    }
    report = "\n".join(codex_hook_lines())
    assert "Stop: trusted" in report and "/hooks" in report


# ---- real contact: the installed codex binary ------------------------------------------------------
def _codex_hooks_list(home: Path, cwd: Path) -> list[dict]:
    """``hooks/list`` from a real ``codex app-server`` running on ``home``."""
    proc = subprocess.Popen(
        ["codex", "app-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "CODEX_HOME": str(home)},
    )
    assert proc.stdin is not None and proc.stdout is not None

    def call(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg) + "\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        while True:
            line = proc.stdout.readline()  # type: ignore[union-attr]
            assert line, (
                proc.stderr.read() if proc.stderr else "codex app-server exited"
            )
            answer = json.loads(line)
            if answer.get("id") == msg["id"]:
                return answer

    try:
        call(
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "clientInfo": {"name": "claudetracing-tests", "version": "0"}
                },
            }
        )
        proc.stdin.write(json.dumps({"method": "initialized"}) + "\n")
        answer = call({"id": 2, "method": "hooks/list", "params": {"cwds": [str(cwd)]}})
    finally:
        proc.terminate()
        proc.wait()
    assert "result" in answer, answer
    (entry,) = answer["result"]["data"]
    assert entry["warnings"] == [] and entry["errors"] == []
    return entry["hooks"]


@pytest.mark.skipif(shutil.which("codex") is None, reason="needs the codex CLI on PATH")
def test_installed_hooks_match_codex_app_server(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    configure_endpoint(
        project, endpoint="http://127.0.0.1:1", agents=("codex",), token="t"
    )
    ours = {s.key: s for s in codex_hook_states(owns_codex_hook)}
    assert len(ours) == len(CODEX_HOOK_EVENTS)

    listed = {h["key"]: h for h in _codex_hooks_list(codex_home(), project)}
    assert {
        k: (h["currentHash"], h["trustStatus"], h["source"]) for k, h in listed.items()
    } == {k: (s.current_hash, "untrusted", "user") for k, s in ours.items()}

    # What Codex writes when the user approves a hook in /hooks; Codex then trusts it.
    stop = next(s for s in ours.values() if s.event == "Stop")
    config = codex_home() / "config.toml"
    doc = (
        tomlkit.parse(config.read_text(encoding="utf-8"))
        if config.exists()
        else tomlkit.document()
    )
    doc["hooks"] = {"state": {stop.key: {"trusted_hash": stop.current_hash}}}
    config.write_text(tomlkit.dumps(doc), encoding="utf-8")
    listed = {
        h["key"]: h["trustStatus"] for h in _codex_hooks_list(codex_home(), project)
    }
    mine = {s.key: s.trust for s in codex_hook_states(owns_codex_hook)}
    assert listed == mine and listed[stop.key] == "trusted"


def test_a_nested_child_ships_after_every_ancestor(awow_door, tree):
    """``SubagentStop`` of a grandchild names only its parent; the root ships first so the door can
    register each generation under the one before it."""
    grandchild = "01a25300-0000-7000-8000-000000000006"
    (codex_home() / "state_5.sqlite").unlink()
    path = codex_rollout(
        codex_home() / "sessions",
        grandchild,
        [
            codex_line(
                "session_meta",
                _meta(
                    grandchild,
                    tree["project"],
                    session_id=ROOT,
                    source={
                        "subagent": {
                            "thread_spawn": {"parent_thread_id": CHILD, "depth": 2}
                        }
                    },
                    thread_source="subagent",
                    agent_role="explorer",
                ),
                0,
            ),
            _message("assistant", "found it", 1),
        ],
    )
    _configure(tree["project"], awow_door)
    payload = _hook(
        "SubagentStop",
        tree["child"],
        tree["project"],
        agent_id=grandchild,
        agent_type="explorer",
        agent_transcript_path=str(path),
    )
    reports = run_ship_hook("codex", payload, detach=False)
    assert [r.native_key for r in reports] == [ROOT, CHILD, grandchild]
    registered = awow_door.sessions[trace_id_for("codex", grandchild)]
    assert (
        registered["parent_id"],
        registered["root_id"],
        registered["subagent_role"],
    ) == (trace_id_for("codex", CHILD), trace_id_for("codex", ROOT), "explorer")
