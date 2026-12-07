"""Session fixtures in each harness's on-disk shape.

Record shapes (keys, nesting, id pairing, spill markers, subagent linkage) follow sessions captured on
a developer machine on 2026-12-06 (Claude Code, Codex cli 0.169, Antigravity, OpenCode, Pi) and Codex
cli 0.174.0 rollouts and thread index read on 2026-12-07. The text is
synthetic: real transcripts are private and this repository is published. Copilot CLI and Gemini CLI
had no local sessions; their fixtures follow claudetracing's Copilot converter and Harbor's Gemini CLI
converter instead.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

# Assembled from parts so no credential-shaped literal sits in the repository (uc_traces' convention).
SECRET_TOKEN = "ghp_" + "SYNTHETICCANARY" + "0" * 21
SECRET_ASSIGNMENT = "SYNTHETIC_DB_PASSWORD=synthetic canary two words"


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


# ---- Claude Code -----------------------------------------------------------------------------------
def claude_entry(
    kind: str, uuid: str, message: dict[str, Any], **extra: Any
) -> dict[str, Any]:
    return {
        "type": kind,
        "uuid": uuid,
        "parentUuid": extra.pop("parentUuid", None),
        "sessionId": extra.pop("sessionId", "sess-1"),
        "isSidechain": extra.pop("isSidechain", False),
        "timestamp": extra.pop("timestamp", "2026-12-06T10:00:00.000Z"),
        "cwd": extra.pop("cwd", "/work/project"),
        "gitBranch": "feat/x",
        "version": "2.9.1",
        "message": message,
        **extra,
    }


def claude_session(
    projects: Path, *, session_id: str = "sess-1", spill_text: str
) -> Path:
    """A main transcript with a spilled Bash result, a credential in a tool result, a usage-bearing
    response split over three entries, and one Agent subagent with its meta.json."""
    proj = projects / "-work-project"
    main = proj / f"{session_id}.jsonl"
    sdir = proj / session_id
    spill = sdir / "tool-results" / "bcss5lnfx.txt"
    spill.parent.mkdir(parents=True, exist_ok=True)
    spill.write_text(spill_text, encoding="utf-8")
    usage = {
        "input_tokens": 120,
        "output_tokens": 45,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 300,
    }
    msg = lambda content: {  # noqa: E731
        "id": "msg_1",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [content],
        "usage": usage,
    }
    records = [
        claude_entry(
            "user",
            "u1",
            {"role": "user", "content": "Run the test suite"},
            sessionId=session_id,
        ),
        claude_entry(
            "assistant",
            "a1",
            msg({"type": "thinking", "thinking": "Plan the run."}),
            sessionId=session_id,
        ),
        claude_entry(
            "assistant",
            "a2",
            msg(
                {
                    "type": "tool_use",
                    "id": "toolu_bash",
                    "name": "Bash",
                    "input": {"command": "pytest"},
                }
            ),
            sessionId=session_id,
        ),
        claude_entry(
            "assistant",
            "a3",
            msg(
                {
                    "type": "tool_use",
                    "id": "toolu_agent",
                    "name": "Agent",
                    "input": {
                        "description": "explore",
                        "prompt": "map it",
                        "subagent_type": "Explore",
                    },
                }
            ),
            sessionId=session_id,
        ),
        claude_entry(
            "user",
            "u2",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_bash",
                        "content": "<persisted-output>\nOutput too large (32.6KB). Full output saved to: "
                        f"{spill}\n\nPreview (first 2KB):\n{spill_text[:200]}\n</persisted-output>",
                    }
                ],
            },
            sessionId=session_id,
            toolUseResult={
                "stdout": spill_text[:200],
                "persistedOutputPath": str(spill),
                "persistedOutputSize": len(spill_text),
            },
        ),
        claude_entry(
            "user",
            "u3",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_agent",
                        "content": f"done; token {SECRET_TOKEN} found in .env",
                    }
                ],
            },
            sessionId=session_id,
            toolUseResult={
                "agentId": "a424aa9116ed40c97",
                "status": "completed",
                "totalDurationMs": 5400,
            },
        ),
        {
            "type": "cost-state",
            "sessionId": session_id,
            "modelUsage": {"claude-opus-5-5": {"costUSD": 0.12}},
        },
    ]
    write_jsonl(main, records)
    sub = sdir / "subagents" / "agent-a424aa9116ed40c97.jsonl"
    write_jsonl(
        sub,
        [
            claude_entry(
                "user",
                "s1",
                {"role": "user", "content": "map it"},
                sessionId=session_id,
                isSidechain=True,
                agentId="a424aa9116ed40c97",
            ),
            claude_entry(
                "assistant",
                "s2",
                {
                    "id": "msg_s",
                    "role": "assistant",
                    "model": "claude-haiku-5-5",
                    "content": [{"type": "text", "text": "mapped"}],
                    "usage": usage,
                },
                sessionId=session_id,
                isSidechain=True,
                agentId="a424aa9116ed40c97",
            ),
        ],
    )
    sub.with_name("agent-a424aa9116ed40c97.meta.json").write_text(
        json.dumps(
            {"agentType": "Explore", "toolUseId": "toolu_agent", "spawnDepth": 1}
        ),
        encoding="utf-8",
    )
    return main


# ---- Codex -----------------------------------------------------------------------------------------
def codex_rollout(
    sessions: Path,
    thread: str,
    records: list[dict[str, Any]],
    *,
    day: str = "2026/12/06",
) -> Path:
    return write_jsonl(
        sessions / day / f"rollout-2026-12-06T17-04-30-{thread}.jsonl", records
    )


def codex_line(
    kind: str, payload: dict[str, Any], ordinal: int, **extra: Any
) -> dict[str, Any]:
    return {
        "timestamp": "2026-12-06T17:04:31.000Z",
        "type": kind,
        "ordinal": ordinal,
        "payload": payload,
        **extra,
    }


# Codex's thread index (``state_5.sqlite``): the two tables claudetracing reads, with the DDL of a
# cli 0.174.0 database (migration 64) copied verbatim.
CODEX_STATE_SCHEMA = """
CREATE TABLE threads (
    id TEXT PRIMARY KEY,
    rollout_path TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    source TEXT NOT NULL,
    model_provider TEXT NOT NULL,
    cwd TEXT NOT NULL,
    title TEXT NOT NULL,
    sandbox_policy TEXT NOT NULL,
    approval_mode TEXT NOT NULL,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    has_user_event INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    archived_at INTEGER,
    git_sha TEXT,
    git_branch TEXT,
    git_origin_url TEXT
, cli_version TEXT NOT NULL DEFAULT '', first_user_message TEXT NOT NULL DEFAULT '', agent_nickname TEXT, agent_role TEXT, memory_mode TEXT NOT NULL DEFAULT 'enabled', model TEXT, reasoning_effort TEXT, agent_path TEXT, created_at_ms INTEGER, updated_at_ms INTEGER, thread_source TEXT, preview TEXT NOT NULL DEFAULT '', recency_at INTEGER NOT NULL DEFAULT 0, recency_at_ms INTEGER NOT NULL DEFAULT 0, history_mode TEXT NOT NULL DEFAULT 'legacy', name TEXT, is_pinned INTEGER NOT NULL DEFAULT 0, thread_section_id TEXT
    REFERENCES thread_sections(id) ON DELETE SET NULL, section_position INTEGER, section_entered_at_ms INTEGER, project_id TEXT
    REFERENCES projects(id) ON DELETE SET NULL, originator TEXT, daybreak_enabled BOOLEAN, creator_user_id TEXT, creator_account_id TEXT, attached_thread_parent_id TEXT);
CREATE TABLE thread_spawn_edges (
    parent_thread_id TEXT NOT NULL,
    child_thread_id TEXT NOT NULL PRIMARY KEY,
    status TEXT NOT NULL
);
"""


def codex_state_db(
    home: Path,
    threads: list[tuple[str, Path, str, str, int]],
    edges: list[tuple[str, str]] = (),  # type: ignore[assignment]
) -> Path:
    """``$CODEX_HOME/state_5.sqlite`` with ``(id, rollout_path, source, cwd, created_at_ms)`` threads
    and ``(parent, child)`` spawn edges. ``source`` is the column's compact JSON / lowercase text."""
    path = home / "state_5.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(CODEX_STATE_SCHEMA)
    for thread_id, rollout, source, cwd, created_ms in threads:
        con.execute(
            "INSERT INTO threads (id, rollout_path, created_at, updated_at, source, model_provider, cwd, "
            "title, sandbox_policy, approval_mode, created_at_ms, updated_at_ms) "
            "VALUES (?, ?, ?, ?, ?, 'openai', ?, '', 'read-only', 'never', ?, ?)",
            (
                thread_id,
                str(rollout),
                created_ms // 1000,
                created_ms // 1000,
                source,
                cwd,
                created_ms,
                created_ms,
            ),
        )
    for parent, child in edges:
        con.execute(
            "INSERT INTO thread_spawn_edges VALUES (?, ?, 'open')", (parent, child)
        )
    con.commit()
    con.close()
    return path


# ---- OpenCode --------------------------------------------------------------------------------------
OPENCODE_SCHEMA = """
CREATE TABLE `session` (`id` text PRIMARY KEY, `project_id` text, `parent_id` text, `slug` text,
  `directory` text NOT NULL, `title` text, `version` text, `time_created` integer NOT NULL,
  `time_updated` integer NOT NULL);
CREATE TABLE `message` (`id` text PRIMARY KEY, `session_id` text NOT NULL, `time_created` integer NOT NULL,
  `time_updated` integer NOT NULL, `data` text NOT NULL);
CREATE INDEX `message_session_time_created_id_idx` ON `message` (`session_id`,`time_created`,`id`);
CREATE TABLE `part` (`id` text PRIMARY KEY, `message_id` text NOT NULL, `session_id` text NOT NULL,
  `time_created` integer NOT NULL, `time_updated` integer NOT NULL, `data` text NOT NULL);
"""


def opencode_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(OPENCODE_SCHEMA)
    return con


def opencode_add(con: sqlite3.Connection, table: str, **row: Any) -> None:
    if "data" in row:
        row["data"] = json.dumps(row["data"])
    cols = ", ".join(row)
    con.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})",
        tuple(row.values()),
    )
