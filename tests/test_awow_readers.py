"""Harness converters: Codex, Antigravity, Copilot, Pi, OpenCode, Gemini CLI, and ATIF v1.8 output."""

import json
from pathlib import Path
import tempfile

from awow_door import ENROLLMENT_TOKEN
from awow_fixtures import (
    SECRET_TOKEN,
    codex_line,
    codex_rollout,
    opencode_add,
    opencode_db,
    write_jsonl,
)
import pytest

from claudetracing.awow import atif
from claudetracing.awow.journal import Journal
from claudetracing.awow.model import SourceRewritten
from claudetracing.awow.readers import agy, copilot, gemini, opencode, pi
from claudetracing.awow.registry import discover, readers
from claudetracing.awow.shipper import Shipper, trace_id_for
from claudetracing.awow.wire import DoorClient
from claudetracing.codex import codex_home

PARENT = "01a24c19-837f-7cb2-b4d3-3cd54b308fd1"
CHILD = "01a24c19-aaaa-7cb2-b4d3-3cd54b308fd2"
USAGE = {
    "input_tokens": 22881,
    "cached_input_tokens": 13696,
    "cache_write_input_tokens": 0,
    "output_tokens": 391,
    "reasoning_output_tokens": 104,
    "total_tokens": 23272,
}


def _shipper(door, tmp_path: Path) -> Shipper:
    return Shipper(
        DoorClient(door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "j.sqlite"),
        readers(),
    )


def _drain(reader, session) -> list:
    return [d for chunk in reader.read(session, {}) for d in chunk.drafts]


# ---- Codex -----------------------------------------------------------------------------------------
@pytest.fixture
def codex_sessions(tmp_path: Path) -> Path:
    sessions = codex_home() / "sessions"
    meta = {
        "id": PARENT,
        "cwd": str(tmp_path / "proj"),
        "cli_version": "0.169.0",
        "source": "cli",
        "originator": "codex_cli",
        "timestamp": "2026-12-06T17:04:30Z",
        "git": {
            "branch": "main",
            "commit_hash": "abc123",
            "repository_url": "https://user:tok@github.com/acme/app.git",
        },
        "base_instructions": {"text": "You are Codex."},
    }
    codex_rollout(
        sessions,
        PARENT,
        [
            codex_line("session_meta", meta, 0),
            codex_line(
                "turn_context",
                {"turn_id": "t1", "model": "gpt-6.2-astra", "effort": "high"},
                1,
            ),
            codex_line(
                "response_item",
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "fix the build"}],
                },
                2,
            ),
            codex_line(
                "response_item",
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "look"}],
                    "encrypted_content": "gAAA",
                },
                3,
            ),
            codex_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {"type": "Reasoning", "summary_text": ["look"]},
                },
                4,
            ),
            codex_line(
                "response_item",
                {
                    "type": "custom_tool_call",
                    "name": "exec",
                    "input": "await run('make')",
                    "call_id": "c1",
                    "status": "completed",
                },
                5,
            ),
            codex_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "CommandExecution",
                        "id": "exec-1",
                        "command": ["make", "test"],
                        "cwd": "/w",
                        "aggregated_output": f"FAILED\nexport TOKEN={SECRET_TOKEN}\n",
                        "exit_code": 2,
                        "duration": {"secs": 1, "nanos": 500_000_000},
                        "status": "completed",
                    },
                },
                6,
            ),
            codex_line(
                "response_item",
                {
                    "type": "custom_tool_call_output",
                    "call_id": "c1",
                    "output": [{"type": "input_text", "text": "exit 2"}],
                },
                7,
            ),
            codex_line(
                "event_msg",
                {"type": "token_count", "info": {"last_token_usage": USAGE}},
                8,
            ),
            codex_line("token_usage_record", {"usage": USAGE, "turn_id": "t1"}, 9),
            codex_line(
                "response_item",
                {
                    "type": "function_call",
                    "namespace": "collaboration",
                    "name": "spawn_agent",
                    "arguments": json.dumps(
                        {"message": "probe", "task_name": "probes"}
                    ),
                    "call_id": "c2",
                },
                10,
            ),
            codex_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "SubAgentActivity",
                        "id": "c2",
                        "kind": "started",
                        "agent_thread_id": CHILD,
                        "agent_path": "/root/probes",
                        "model": "gpt-6.2-mini",
                    },
                },
                11,
            ),
            codex_line(
                "response_item",
                {
                    "type": "function_call_output",
                    "call_id": "c2",
                    "output": '{"task_name":"/root/probes"}',
                },
                12,
            ),
            codex_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {"type": "AgentMessage", "content": "done"},
                },
                13,
            ),
        ],
    )
    child_meta = {
        "id": CHILD,
        "cwd": str(tmp_path / "proj"),
        "cli_version": "0.169.0",
        "thread_source": "subagent",
        "subagent_history_start_ordinal": 3,
        "source": {
            "subagent": {"thread_spawn": {"parent_thread_id": PARENT, "depth": 1}}
        },
    }
    codex_rollout(
        sessions,
        CHILD,
        [
            codex_line("session_meta", child_meta, 0),
            codex_line("session_meta", meta, 1),
            codex_line(
                "response_item",
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "fix the build"}],
                },
                2,
                metadata={"inherited_user_message": True},
            ),
            codex_line(
                "response_item",
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "probed"}],
                },
                4,
            ),
        ],
    )
    return sessions


def test_codex_rollout_nests_exec_commands_counts_tokens_once_and_links_the_spawned_child(
    awow_door, tmp_path, codex_sessions
):
    (parent_ref,) = discover(
        "codex", tmp_path / "proj"
    )  # the child ships with its parent, not alone
    assert parent_ref.native_key == PARENT
    reports = _shipper(awow_door, tmp_path).ship(parent_ref)
    assert [r.native_key for r in reports] == [PARENT, CHILD]

    pid, cid = trace_id_for("codex", PARENT), trace_id_for("codex", CHILD)
    steps = awow_door.stream(pid).steps
    by_tool = {(s["kind"], s["tool_name"]): s for s in steps if s["tool_name"]}
    exec_call = by_tool[("tool_call", "exec")]
    nested = by_tool[("tool_call", "exec_command")]
    result = by_tool[("tool_result", "exec_command")]
    assert (
        nested["parent_step_seq"] == exec_call["seq"]
        and nested["inline_text"] == "make test"
    )
    assert (result["exit_code"], result["is_error"], result["duration_ms"]) == (
        2,
        True,
        1500,
    )
    assert (
        SECRET_TOKEN in result["inline_text"]
        and result["payload_class"] == "secret_bearing"
        and "api_token" in result["attributes"]["credential_flags"]
    )

    assert sum(s["input_tokens"] or 0 for s in steps) == 22881 - 13696
    assert sum(s["cache_read_tokens"] or 0 for s in steps) == 13696
    kinds = [s["attributes"].get("native_type") for s in steps]
    assert (
        "item_completed:AgentMessage" not in kinds
        and "item_completed:Reasoning" not in kinds
    )
    assert [s["kind"] for s in steps].count("thinking") == 1

    spawn = by_tool[("tool_call", "spawn_agent")]
    child = awow_door.sessions[cid]
    assert (child["parent_id"], child["root_id"], child["parent_step_seq"]) == (
        pid,
        pid,
        spawn["seq"],
    )
    start = next(s for s in steps if s["kind"] == "subagent_start")
    assert start["parent_step_seq"] == spawn["seq"]
    session = awow_door.sessions[pid]
    # credentials stripped from the remote
    assert session["repo_url"] == "https://github.com/acme/app.git"
    assert (session["git_sha"], session["harness_version"]) == ("abc123", "0.169.0")
    child_steps = awow_door.stream(cid).steps
    inherited = [s for s in child_steps if s["kind"] == "user_prompt"]
    assert inherited and all(
        s["attributes"].get("is_copied_context") for s in inherited
    )


def test_codex_hook_finds_the_rollout_by_thread_id(
    awow_door, tmp_path, codex_sessions, monkeypatch
):
    from claudetracing.awow.endpoint import configure_endpoint
    from claudetracing.awow.run import run_ship_hook

    project = tmp_path / "proj"
    project.mkdir()
    configure_endpoint(
        project, endpoint=awow_door.endpoint, agents=("codex",), token=ENROLLMENT_TOKEN
    )
    reports = run_ship_hook(
        "codex", {"thread-id": PARENT, "cwd": str(project)}, detach=False
    )
    assert [r.native_key for r in reports] == [PARENT, CHILD] and all(
        r.steps for r in reports
    )


# ---- Antigravity -----------------------------------------------------------------------------------
@pytest.fixture
def brain(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return agy.brain_root()


def _agy_log(brain: Path, conv: str, steps: list[dict]) -> Path:
    return write_jsonl(
        brain / conv / ".system_generated" / "logs" / "transcript_full.jsonl", steps
    )


def test_agy_pairs_results_by_step_index_reads_step_spills_and_links_subagents(
    awow_door, tmp_path, brain
):
    conv, child = "069c40ec-0000", "1e05f87e-0000"
    spill = brain / conv / ".system_generated" / "steps" / "4" / "output.txt"
    spill.parent.mkdir(parents=True)
    spill.write_text("full output " * 400, encoding="utf-8")
    _agy_log(
        brain,
        conv,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "status": "DONE",
                "content": "<USER_REQUEST>go</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "model": "gemini-4-carbon-high",
                "thinking": "plan",
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_tokens": 2,
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "ls"}},
                    {
                        "name": "invoke_subagent",
                        "args": {"Prompt": "help", "Role": "r"},
                    },
                    {"name": "read_file", "args": {"TargetFile": "/w/a.py"}},
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "RUNNING",
                "content": "started",
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "status": "DONE",
                "content": 'Created the following subagent:\n{"conversationId":"'
                + child
                + '","logAbsoluteUri":"file:///x"}',
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "content": "a.txt",
            },  # same index, appended again
            {
                "step_index": 4,
                "type": "GENERIC",
                "status": "DONE",
                "content": f"The tool's output was truncated. You can find the full output in a file at file://{spill}.\n",
            },
        ],
    )
    _agy_log(
        brain,
        child,
        [
            {
                "step_index": 0,
                "type": "SYSTEM_MESSAGE",
                "status": "DONE",
                "content": "hello",
            }
        ],
    )
    session = agy.session_ref(
        brain / conv / ".system_generated" / "logs" / "transcript.jsonl"
    )
    assert session.path.name == "transcript_full.jsonl"

    _shipper(awow_door, tmp_path).ship(session)
    steps = awow_door.stream(trace_id_for("antigravity", conv)).steps
    results = [s for s in steps if s["kind"] == "tool_result"]
    assert [(r["tool_use_id"], r["tool_name"]) for r in results] == [
        ("agy-1-0", "run_command"),
        ("agy-1-1", "invoke_subagent"),
        ("agy-1-0", "run_command"),
        ("agy-1-2", "read_file"),
    ]
    assert awow_door.content(results[-1]) == "full output " * 400
    assert results[-1]["attributes"]["spill"]["name"] == "steps/4/output.txt"
    call = next(
        s for s in steps if s["tool_use_id"] == "agy-1-2" and s["kind"] == "tool_call"
    )
    assert call["files_touched"] == ["/w/a.py"]
    linked = awow_door.sessions[trace_id_for("antigravity", child)]
    invoke = next(
        s for s in steps if s["tool_use_id"] == "agy-1-1" and s["kind"] == "tool_call"
    )
    assert linked["parent_step_seq"] == invoke["seq"]


def test_agy_refuses_a_spill_path_outside_its_own_step(tmp_path, brain):
    conv = "conv-x"
    other = brain / "other" / ".system_generated" / "steps" / "3" / "output.txt"
    other.parent.mkdir(parents=True)
    other.write_text("someone else's output", encoding="utf-8")
    (brain / conv / ".system_generated" / "steps" / "3").mkdir(
        parents=True
    )  # its own step dir exists
    log = _agy_log(
        brain,
        conv,
        [
            {
                "step_index": 3,
                "type": "GENERIC",
                "status": "DONE",
                "content": f"full output in a file at file://{other}.\n",
            },
        ],
    )
    (draft,) = _drain(agy.AgyReader(), agy.session_ref(log))
    assert (
        draft.truncation_reason == "spill_outside_root"
        and "someone else's" not in draft.text
    )


# ---- Copilot ---------------------------------------------------------------------------------------
def test_copilot_events_fold_duplicate_starts_prefer_full_output_and_nest_subagent_work(
    tmp_path,
):
    log = write_jsonl(
        tmp_path / "session-state" / "abc" / "events.jsonl",
        [
            {
                "type": "session.start",
                "timestamp": "t0",
                "data": {"copilotVersion": "1.2.0"},
            },
            {"type": "user.message", "timestamp": "t1", "data": {"content": "review"}},
            {
                "type": "assistant.message",
                "timestamp": "t2",
                "data": {
                    "model": "gpt-6",
                    "reasoningText": "delegate",
                    "content": "",
                    "toolRequests": [
                        {
                            "toolCallId": "tc-task",
                            "name": "task",
                            "arguments": {"prompt": "x"},
                        }
                    ],
                },
            },
            {
                "type": "tool.execution_start",
                "timestamp": "t3",
                "data": {"toolCallId": "tc-task", "toolName": "task"},
            },
            {
                "type": "subagent.started",
                "timestamp": "t4",
                "data": {"toolCallId": "tc-task", "agentName": "reviewer"},
            },
            {
                "type": "assistant.message",
                "timestamp": "t5",
                "data": {
                    "parentToolCallId": "tc-task",
                    "content": "",
                    "toolRequests": [
                        {
                            "toolCallId": "tc-grep",
                            "name": "grep",
                            "arguments": '{"path": "src/a.py"}',
                        }
                    ],
                },
            },
            {
                "type": "tool.execution_complete",
                "timestamp": "t6",
                "data": {
                    "parentToolCallId": "tc-task",
                    "toolCallId": "tc-grep",
                    "success": True,
                    "result": {
                        "content": "3 hits (truncated)",
                        "detailedContent": "a\nb\nc",
                    },
                },
            },
            {
                "type": "tool.execution_complete",
                "timestamp": "t7",
                "data": {
                    "toolCallId": "tc-task",
                    "success": False,
                    "error": {"message": "timeout"},
                    "result": None,
                },
            },
        ],
    )
    session = copilot.session_ref(log)
    assert session.native_key == "abc"
    drafts = _drain(copilot.CopilotReader(), session)
    kinds = [(d.kind, d.tool_use_id) for d in drafts]
    assert ("tool_call", "tc-task") in kinds and kinds.count(
        ("tool_call", "tc-task")
    ) == 1
    grep_call = next(
        d for d in drafts if d.kind == "tool_call" and d.tool_use_id == "tc-grep"
    )
    assert grep_call.parent_ref == "tc-task" and grep_call.files_touched == ["src/a.py"]
    grep_result = next(
        d for d in drafts if d.kind == "tool_result" and d.tool_use_id == "tc-grep"
    )
    assert grep_result.text == "a\nb\nc" and grep_result.parent_ref == "tc-task"
    failed = next(
        d for d in drafts if d.kind == "tool_result" and d.tool_use_id == "tc-task"
    )
    assert failed.is_error and "timeout" in failed.text
    assert any(d.kind == "subagent_start" and d.parent_ref == "tc-task" for d in drafts)


# ---- Pi --------------------------------------------------------------------------------------------
def test_pi_keeps_every_branch_of_its_tree_and_reads_the_bash_spill(
    awow_door, tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    full = tmp_path / "tmp" / "pi-bash-0123456789abcdef.log"
    full.write_text("x\n" * 3000, encoding="utf-8")
    usage = {
        "input": 100,
        "output": 20,
        "cacheRead": 50,
        "cacheWrite": 5,
        "cost": {"total": 0.01},
    }
    path = write_jsonl(
        pi.sessions_root() / "--work-proj--" / "2026-12-06T10-00-00-000Z_0193.jsonl",
        [
            {
                "type": "session",
                "version": 3,
                "id": "0193-pi",
                "timestamp": "t0",
                "cwd": str(tmp_path / "proj"),
            },
            {
                "type": "message",
                "id": "e1",
                "parentId": None,
                "timestamp": "t1",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "list files"}],
                },
            },
            {
                "type": "message",
                "id": "e2",
                "parentId": "e1",
                "timestamp": "t2",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "usage": usage,
                    "content": [
                        {"type": "thinking", "thinking": "bash it"},
                        {
                            "type": "toolCall",
                            "id": "call_1",
                            "name": "bash",
                            "arguments": {"command": "ls"},
                        },
                    ],
                },
            },
            {
                "type": "message",
                "id": "e3",
                "parentId": "e2",
                "timestamp": "t3",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "call_1",
                    "toolName": "bash",
                    "isError": False,
                    "content": [
                        {
                            "type": "text",
                            "text": "x\n[Showing lines 1-10 of 3000. Full output: ...]",
                        }
                    ],
                    "details": {"fullOutputPath": str(full)},
                },
            },
            {
                "type": "message",
                "id": "e4",
                "parentId": "e1",
                "timestamp": "t4",  # a second branch from e1
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "actually, just count them"}],
                },
            },
            {
                "type": "model_change",
                "id": "e5",
                "parentId": "e4",
                "timestamp": "t5",
                "provider": "x",
                "modelId": "y",
            },
        ],
    )
    assert [r.native_key for r in discover("pi", tmp_path / "proj")] == ["0193-pi"]
    _shipper(awow_door, tmp_path).ship(pi.session_ref(path))
    steps = awow_door.stream(trace_id_for("pi", "0193-pi")).steps
    seq_of = {s["inline_text"]: s["seq"] for s in steps if s["kind"] == "user_prompt"}
    first_prompt = seq_of["list files"]
    assert (
        steps[seq_of["actually, just count them"]]["parent_step_seq"] == first_prompt
    )  # branch kept
    thinking = next(s for s in steps if s["kind"] == "thinking")
    assert thinking["parent_step_seq"] == first_prompt
    assert (
        thinking["input_tokens"],
        thinking["cache_read_tokens"],
        thinking["output_tokens"],
    ) == (100, 50, 20)
    result = next(s for s in steps if s["kind"] == "tool_result")
    assert awow_door.content(result) == "x\n" * 3000 and result["tool_name"] == "bash"

    doc = pi.trajectory(path)
    assert atif.validate(doc) == []
    agent = next(s for s in doc["steps"] if s["source"] == "agent")
    assert agent["observation"]["results"][0]["source_call_id"] == "call_1"


# ---- OpenCode --------------------------------------------------------------------------------------
@pytest.fixture
def opencode_store(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    con = opencode_db(opencode.database())
    proj = str(tmp_path / "proj")
    opencode_add(
        con,
        "session",
        id="ses_parent",
        directory=proj,
        version="1.4.0",
        time_created=1,
        time_updated=1,
    )
    opencode_add(
        con,
        "session",
        id="ses_child",
        parent_id="ses_parent",
        directory=proj,
        time_created=5,
        time_updated=5,
    )
    out = opencode.data_root() / "tool-output" / "tool_abc"
    out.parent.mkdir(parents=True)
    out.write_text("line\n" * 2000, encoding="utf-8")
    opencode_add(
        con,
        "message",
        id="msg_1",
        session_id="ses_parent",
        time_created=10,
        time_updated=10,
        data={"role": "user", "time": {"created": 10}},
    )
    opencode_add(
        con,
        "part",
        id="prt_1",
        message_id="msg_1",
        session_id="ses_parent",
        time_created=10,
        time_updated=10,
        data={"type": "text", "text": "build it"},
    )
    opencode_add(
        con,
        "message",
        id="msg_2",
        session_id="ses_parent",
        time_created=20,
        time_updated=30,
        data={
            "role": "assistant",
            "modelID": "claude-opus-5-5",
            "time": {"created": 20, "completed": 30},
        },
    )
    parts = [
        {"type": "step-start"},
        {"type": "reasoning", "text": "think"},
        {
            "type": "tool",
            "callID": "call_bash",
            "tool": "bash",
            "state": {
                "status": "completed",
                "input": {"command": "make"},
                "output": "line\n(truncated)",
                "metadata": {"truncated": True, "outputPath": str(out), "exit": 0},
                "time": {"start": 21, "end": 25},
            },
        },
        {
            "type": "tool",
            "callID": "call_task",
            "tool": "task",
            "state": {
                "status": "completed",
                "input": {"prompt": "sub", "subagent_type": "explore"},
                "output": "task_id: ses_child",
                "metadata": {"sessionId": "ses_child"},
                "time": {"start": 25, "end": 28},
            },
        },
        {"type": "patch", "files": ["src/app.py"], "hash": "h"},
        {
            "type": "step-finish",
            "cost": 0.02,
            "tokens": {
                "input": 300,
                "output": 40,
                "reasoning": 5,
                "cache": {"read": 700, "write": 10},
            },
        },
        {"type": "step-start"},
        {"type": "text", "text": "built"},
        {
            "type": "step-finish",
            "cost": 0.01,
            "tokens": {"input": 10, "output": 3, "cache": {"read": 0, "write": 0}},
        },
    ]
    for i, part in enumerate(parts):
        opencode_add(
            con,
            "part",
            id=f"prt_2_{i:02d}",
            message_id="msg_2",
            session_id="ses_parent",
            time_created=20 + i,
            time_updated=20 + i,
            data=part,
        )
    opencode_add(
        con,
        "message",
        id="msg_c1",
        session_id="ses_child",
        time_created=26,
        time_updated=26,
        data={"role": "user", "time": {"created": 26}},
    )
    opencode_add(
        con,
        "part",
        id="prt_c1",
        message_id="msg_c1",
        session_id="ses_child",
        time_created=26,
        time_updated=26,
        data={"type": "text", "text": "sub"},
    )
    return con


def test_opencode_snapshot_ships_settled_messages_links_task_children_and_validates_as_atif(
    awow_door, tmp_path, opencode_store
):
    (root_ref,) = discover("opencode", tmp_path / "proj")
    assert root_ref.native_key == "ses_parent"
    reports = _shipper(awow_door, tmp_path).ship(root_ref)
    assert [r.native_key for r in reports] == ["ses_parent", "ses_child"]
    steps = awow_door.stream(trace_id_for("opencode", "ses_parent")).steps
    assert [s["kind"] for s in steps] == [
        "user_prompt",
        "thinking",
        "tool_call",
        "tool_call",
        "tool_result",
        "tool_result",
        "assistant_message",
    ]
    thinking = steps[1]
    assert (
        thinking["input_tokens"],
        thinking["cache_read_tokens"],
        thinking["cache_write_tokens"],
    ) == (300, 700, 10)
    bash_result = steps[4]
    assert (
        awow_door.content(bash_result) == "line\n" * 2000
        and bash_result["duration_ms"] == 4
    )
    assert steps[2]["files_touched"] == ["src/app.py"]
    child = awow_door.sessions[trace_id_for("opencode", "ses_child")]
    assert (
        child["parent_step_seq"] == steps[3]["seq"]
        and child["subagent_role"] == "explore"
    )

    doc = opencode.trajectory("ses_parent", opencode.database())
    assert atif.validate(doc) == []
    assert [s["source"] for s in doc["steps"]] == ["user", "agent", "agent"]
    assert doc["final_metrics"]["total_prompt_tokens"] == 1010


def test_opencode_waits_for_an_unfinished_reply_and_restarts_after_a_revert(
    awow_door, tmp_path, opencode_store
):
    con = opencode_store
    opencode_add(
        con,
        "message",
        id="msg_3",
        session_id="ses_parent",
        time_created=40,
        time_updated=40,
        data={"role": "user", "time": {"created": 40}},
    )
    opencode_add(
        con,
        "message",
        id="msg_4",
        session_id="ses_parent",
        time_created=41,
        time_updated=41,
        data={"role": "assistant", "time": {"created": 41}},
    )  # still streaming
    session = opencode.session_ref("ses_parent")
    shipper = _shipper(awow_door, tmp_path)
    shipper.ship(session)
    row = shipper.journal.stream(
        awow_door.endpoint, trace_id_for("opencode", "ses_parent")
    )
    assert row.position == {"messages": 3, "last_id": "msg_3"}

    con.execute(
        "UPDATE message SET data = ? WHERE id = 'msg_4'",
        (json.dumps({"role": "assistant", "time": {"created": 41, "completed": 50}}),),
    )
    shipper.ship(session)
    assert (
        shipper.journal.stream(awow_door.endpoint, row.trace_id).position["messages"]
        == 4
    )

    con.execute("DELETE FROM message WHERE id IN ('msg_3', 'msg_4')")  # /undo
    with pytest.raises(SourceRewritten):
        list(
            opencode.OpenCodeReader().read(session, {"messages": 4, "last_id": "msg_4"})
        )
    (report, *_) = shipper.ship(session)
    assert report.rotated


# ---- Gemini CLI ------------------------------------------------------------------------------------
def test_gemini_session_follows_harbors_mapping_and_waits_for_running_tools(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    project = tmp_path / "proj"
    chats = gemini.chats_dir(project)
    chats.mkdir(parents=True)
    doc = {
        "sessionId": "g-1",
        "startTime": "t0",
        "messages": [
            {"id": "m1", "timestamp": "t1", "type": "user", "content": "find bugs"},
            {
                "id": "m2",
                "timestamp": "t2",
                "type": "gemini",
                "model": "gemini-3-pro",
                "content": "checking",
                "thoughts": [{"subject": "Plan", "description": "grep first"}],
                "tokens": {
                    "input": 900,
                    "output": 30,
                    "cached": 400,
                    "thoughts": 12,
                    "tool": 0,
                },
                "toolCalls": [
                    {
                        "id": "fc-1",
                        "name": "grep",
                        "args": {"pattern": "TODO", "path": "src"},
                        "status": "success",
                        "result": [
                            {
                                "functionResponse": {
                                    "id": "fc-1",
                                    "name": "grep",
                                    "response": {"output": "src/a.py:3: TODO"},
                                }
                            }
                        ],
                    }
                ],
            },
            {
                "id": "m3",
                "timestamp": "t3",
                "type": "gemini",
                "content": "",
                "toolCalls": [
                    {
                        "id": "fc-2",
                        "name": "run_shell",
                        "args": {"command": "pytest"},
                        "status": "executing",
                    }
                ],
            },
        ],
    }
    path = chats / "session-2026-12-06T10-00-g1.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    (ref,) = discover("gemini", project)
    chunks = list(gemini.GeminiReader().read(ref, {}))
    # m3 waits for its running tool
    assert [c.position["last_id"] for c in chunks] == ["m1", "m2"]
    drafts = [d for c in chunks for d in c.drafts]
    assert [d.kind for d in drafts] == [
        "user_prompt",
        "thinking",
        "assistant_message",
        "tool_call",
        "tool_result",
    ]
    assert (
        drafts[1].input_tokens,
        drafts[1].cache_read_tokens,
        drafts[1].output_tokens,
    ) == (500, 400, 42)
    assert drafts[4].text == "src/a.py:3: TODO" and drafts[3].files_touched == ["src"]
    traj = gemini.trajectory(path)
    assert atif.validate(traj) == [] and traj["agent"]["name"] == "gemini-cli"


def test_atif_validate_rejects_what_harbor_rejects():
    good = atif.trajectory(
        [
            {"source": "user", "message": "hi"},
            {
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "a", "function_name": "f", "arguments": {}}
                ],
                "observation": {"results": [{"source_call_id": "a", "content": "ok"}]},
            },
        ],
        session_id="s",
        agent_name="x",
    )
    assert atif.validate(good) == []
    bad = json.loads(json.dumps(good))
    bad["steps"][0]["model_name"] = "m"  # agent-only field on a user step
    bad["steps"][1]["observation"]["results"][0]["source_call_id"] = "missing"
    bad["steps"][1]["step_id"] = 7
    errors = atif.validate(bad)
    assert len(errors) == 3
