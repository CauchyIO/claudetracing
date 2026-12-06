"""OpenCode: ``$XDG_DATA_HOME/opencode/opencode.db`` (SQLite, WAL), read through a read-only snapshot.

Tables ``session``, ``message`` and ``part`` hold JSON ``data`` columns. A session's messages ship in
``(time_created, id)`` order; a message ships once it is settled (an assistant message has
``time.completed`` or ``error``, or a later message exists). The cursor is a snapshot watermark,
``{"messages": k, "last_id": ...}``: if the k-th message is no longer the one shipped (a revert), the
stream starts a new generation.

Each message becomes ATIF steps with Harbor's OpenCode mapping: a ``user`` message is one user step; an
assistant message is one agent step per ``step-start`` .. ``step-finish`` group (text, reasoning, tool
parts as calls with their observations, ``step-finish`` tokens and cost as metrics). A ``task`` tool part
names its child session in ``state.metadata.sessionId``; that child ships as a child session. A truncated
tool output's full text is ``state.metadata.outputPath`` under ``tool-output/`` (old ones get deleted).
"""

from collections.abc import Iterator
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from claudetracing.awow import atif
from claudetracing.awow.model import (
    Chunk,
    Draft,
    ParentLink,
    SessionRef,
    SourceRewritten,
)
from claudetracing.awow.readers import jsonl
from claudetracing.awow.readers.spill import resolve

HARNESS = "opencode"
_SPILL_NAME = re.compile(r"tool_[A-Za-z0-9]+")


def data_root() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "opencode"


def database() -> Path:
    return data_root() / "opencode.db"


def _connect(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.execute("BEGIN")  # one read snapshot for the whole pass
    return con


def _iso(ms: Any) -> str | None:
    if not isinstance(ms, (int, float)):
        return None
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def session_ref(
    session_id: str, db: Path | None = None, parent: ParentLink | None = None
) -> SessionRef:
    db = db or database()
    if parent is None:
        with closing(_connect(db)) as con:
            row = con.execute(
                "SELECT parent_id FROM session WHERE id = ?", (session_id,)
            ).fetchone()
        if row and row[0]:
            parent = ParentLink(HARNESS, str(row[0]))
    return SessionRef(HARNESS, session_id, db, parent=parent)


def _settled(msg: dict[str, Any], is_last: bool) -> bool:
    if msg.get("role") != "assistant" or not is_last:
        return True
    return bool((msg.get("time") or {}).get("completed") or msg.get("error"))


def _tool_observation(part: dict[str, Any]) -> dict[str, Any] | None:
    state = part.get("state") or {}
    status = state.get("status")
    if status not in ("completed", "error"):
        return None
    meta = jsonl.as_dict(state.get("metadata"))
    timing = state.get("time") or {}
    extra: dict[str, Any] = {
        "tool_name": part.get("tool"),
        "is_error": status == "error",
        "status": status,
        "title": state.get("title"),
        "timestamp": _iso(timing.get("end")),
    }
    if isinstance(timing.get("start"), (int, float)) and isinstance(
        timing.get("end"), (int, float)
    ):
        extra["duration_ms"] = int(timing["end"] - timing["start"])
    if isinstance(meta.get("exit"), int):
        extra["exit_code"] = meta["exit"]
    content = state.get("output") if status == "completed" else state.get("error")
    content = (
        content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    )
    if meta.get("outputPath"):
        spill = resolve(
            str(meta["outputPath"]), data_root() / "tool-output", _SPILL_NAME
        )
        extra["spill"] = {"name": spill.name, "bytes": spill.size}
        if spill.text is not None:
            content = spill.text
        else:
            extra["truncation_reason"] = spill.reason
    elif meta.get("truncated"):
        extra["truncation_reason"] = "upstream_truncated"
    return {
        "source_call_id": part.get("callID") or part.get("id"),
        "content": content,
        "extra": extra,
    }


def message_steps(
    msg_id: str, msg: dict[str, Any], parts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """ATIF steps for one OpenCode message (Harbor's step-start/step-finish grouping)."""
    created = _iso((msg.get("time") or {}).get("created"))
    base_extra = {"native_type": f"message:{msg.get('role')}", "native_id": msg_id}
    if msg.get("role") == "user":
        text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")
        return [
            {
                "timestamp": created,
                "source": "user",
                "message": text,
                "extra": base_extra,
            }
        ]
    model = msg.get("modelID")
    groups: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for part in parts:
        ptype = part.get("type")
        if ptype == "step-start" or current is None:
            current = {"parts": [], "finish": None}
            groups.append(current)
            if ptype == "step-start":
                continue
        if ptype == "step-finish":
            current["finish"] = part
            current = None
            continue
        current["parts"].append(part)
    steps: list[dict[str, Any]] = []
    for group in groups:
        texts, reasoning, calls, results, files = [], [], [], [], []
        for part in group["parts"]:
            ptype = part.get("type")
            if ptype == "text" and part.get("text"):
                texts.append(part["text"])
            elif ptype == "reasoning" and part.get("text"):
                reasoning.append(part["text"])
            elif ptype == "patch":
                files.extend(part.get("files") or [])
            elif ptype == "tool":
                state = part.get("state") or {}
                args = state.get("input")
                call_id = str(part.get("callID") or part.get("id"))
                calls.append(
                    {
                        "tool_call_id": call_id,
                        "function_name": str(part.get("tool") or "unknown"),
                        "arguments": args
                        if isinstance(args, dict)
                        else ({"value": args} if args else {}),
                    }
                )
                result = _tool_observation(part)
                if result is not None:
                    results.append(result)
        finish = group["finish"] or {}
        tokens = finish.get("tokens") or {}
        cache = tokens.get("cache") or {}
        metrics = None
        if tokens:
            metrics = {
                "prompt_tokens": int(tokens.get("input") or 0)
                + int(cache.get("read") or 0),
                "completion_tokens": tokens.get("output"),
                "cached_tokens": cache.get("read"),
                "cost_usd": finish.get("cost") or None,
                "extra": {
                    "cache_write_tokens": cache.get("write"),
                    "reasoning_tokens": tokens.get("reasoning"),
                },
            }
        extra = dict(base_extra)
        if files:
            extra["files"] = files
        if msg.get("error"):
            extra["is_error"] = True
            texts.append(json.dumps(msg["error"], ensure_ascii=False))
        steps.append(
            {
                "timestamp": created,
                "source": "agent",
                "model_name": model,
                "message": "\n".join(texts),
                "reasoning_content": "\n\n".join(reasoning) or None,
                "tool_calls": calls or None,
                "observation": {"results": results} if results else None,
                "metrics": metrics,
                "llm_call_count": 1,
                "extra": extra,
            }
        )
    return steps


def _rows(
    con: sqlite3.Connection, session_id: str
) -> list[tuple[str, dict[str, Any], list[dict[str, Any]]]]:
    msgs = con.execute(
        "SELECT id, data FROM message WHERE session_id = ? ORDER BY time_created, id",
        (session_id,),
    ).fetchall()
    parts: dict[str, list[dict[str, Any]]] = {}
    for message_id, data in con.execute(
        "SELECT message_id, data FROM part WHERE session_id = ? ORDER BY message_id, id",
        (session_id,),
    ):
        parts.setdefault(message_id, []).append(json.loads(data))
    return [(mid, json.loads(data), parts.get(mid, [])) for mid, data in msgs]


def trajectory(session_id: str, db: Path | None = None) -> dict[str, Any]:
    with closing(_connect(db or database())) as con:
        rows = _rows(con, session_id)
        info = con.execute(
            "SELECT version, directory FROM session WHERE id = ?", (session_id,)
        ).fetchone()
    steps = [s for mid, msg, parts in rows for s in message_steps(mid, msg, parts)]
    models = [s["model_name"] for s in steps if s.get("model_name")]
    return atif.trajectory(
        steps,
        session_id=session_id,
        agent_name="opencode",
        agent_version=str(info[0]) if info and info[0] else "unknown",
        model_name=models[0] if models else None,
    )


class OpenCodeReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        with closing(_connect(session.path)) as con:
            row = con.execute(
                "SELECT version, directory, time_created FROM session WHERE id = ?",
                (session.native_key,),
            ).fetchone()
        if row is None:
            return {}
        return {"harness_version": row[0], "cwd": row[1], "started_at": _iso(row[2])}

    def children(self, session: SessionRef) -> list[SessionRef]:
        return []

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        with closing(_connect(session.path)) as con:
            rows = _rows(con, session.native_key)
        shipped = int(position.get("messages", 0))
        if shipped:
            if len(rows) < shipped or rows[shipped - 1][0] != position.get("last_id"):
                raise SourceRewritten(
                    f"session {session.native_key}: message {shipped} is no longer {position.get('last_id')}"
                )
        for i in range(shipped, len(rows)):
            mid, msg, parts = rows[i]
            if not _settled(msg, is_last=i == len(rows) - 1):
                return
            drafts: list[Draft] = [
                d for s in message_steps(mid, msg, parts) for d in atif.step_rows(s)
            ]
            children = [
                SessionRef(
                    HARNESS,
                    str(child),
                    session.path,
                    parent=ParentLink(
                        HARNESS,
                        session.native_key,
                        ref=str(p.get("callID") or p.get("id")),
                    ),
                    subagent_role=((p.get("state") or {}).get("input") or {}).get(
                        "subagent_type"
                    ),
                )
                for p in parts
                if p.get("type") == "tool"
                and (
                    child := (
                        ((p.get("state") or {}).get("metadata") or {}).get("sessionId")
                    )
                )
            ]
            yield Chunk(
                drafts
                or [Draft("system", attributes={"native_type": "empty_message"})],
                {"messages": i + 1, "last_id": mid},
                children,
            )
