"""Gemini CLI: ``~/.gemini/tmp/<sha256(project root)>/chats/session-*.json``, rewritten on every update.

No Gemini CLI session exists on the development machine, so this follows Harbor's Gemini CLI converter
(``harbor/agents/installed/gemini_cli.py``) field for field: ``messages[]`` of ``type`` ``user`` /
``gemini`` / ``info`` / ``error`` / ``warning``, with ``content``, ``thoughts[]``, ``tokens{input, output,
cached, thoughts, tool}``, ``model`` and ``toolCalls[{id, name, args, result[functionResponse], status,
resultDisplay}]``. The tests use fixtures in that shape, not captured sessions.

The file is a document, so the cursor is a snapshot watermark ``{"messages": k, "last_id": ...}``.
The last message ships once its tool calls are all terminal; a changed k-th id starts a new generation.
"""

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
from typing import Any

from claudetracing.awow import atif
from claudetracing.awow.model import Chunk, SessionRef, SourceRewritten

HARNESS = "gemini_cli"
_TERMINAL = {"success", "error", "cancelled"}


def chats_dir(project_root: Path) -> Path:
    digest = hashlib.sha256(str(project_root).encode("utf-8")).hexdigest()
    return Path.home() / ".gemini" / "tmp" / digest / "chats"


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a Gemini CLI session document")
    return data


def session_ref(path: Path) -> SessionRef:
    doc = _load(path)
    return SessionRef(HARNESS, str(doc.get("sessionId") or Path(path).stem), Path(path))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def _settled(msg: dict[str, Any], is_last: bool) -> bool:
    if not is_last or msg.get("type") != "gemini":
        return True
    return all(
        str(tc.get("status", "success")) in _TERMINAL
        for tc in msg.get("toolCalls") or []
    )


def message_step(msg: dict[str, Any]) -> dict[str, Any]:
    """One ATIF step for one Gemini CLI message (Harbor's mapping)."""
    ts = msg.get("timestamp")
    mtype = msg.get("type")
    extra: dict[str, Any] = {
        "native_type": f"message:{mtype}",
        "native_id": msg.get("id"),
    }
    if mtype == "user":
        return {
            "timestamp": ts,
            "source": "user",
            "message": _text(msg.get("content")),
            "extra": extra,
        }
    if mtype != "gemini":
        if mtype == "error":
            extra["is_error"] = True
        return {
            "timestamp": ts,
            "source": "system",
            "message": _text(msg.get("content")),
            "extra": extra,
        }
    thoughts = [
        f"{t.get('subject', '')}: {t.get('description', '')}".strip(": ")
        for t in msg.get("thoughts") or []
        if isinstance(t, dict)
    ]
    calls, results = [], []
    for tc in msg.get("toolCalls") or []:
        call_id = str(tc.get("id") or "")
        args = tc.get("args")
        calls.append(
            {
                "tool_call_id": call_id,
                "function_name": str(tc.get("name") or "unknown"),
                "arguments": args if isinstance(args, dict) else {"value": args},
            }
        )
        output = None
        for item in tc.get("result") or []:
            if isinstance(item, dict):
                response = (item.get("functionResponse") or {}).get("response") or {}
                output = response.get("output", response.get("error", output))
        if output is None:
            output = tc.get("resultDisplay")
        status = tc.get("status")
        results.append(
            {
                "source_call_id": call_id,
                "content": output
                if isinstance(output, str)
                else json.dumps(output, ensure_ascii=False),
                "extra": {
                    "tool_name": tc.get("name"),
                    "status": status,
                    "is_error": status == "error",
                    "timestamp": tc.get("timestamp"),
                },
            }
        )
    tokens = msg.get("tokens") or {}
    metrics = None
    if tokens:
        metrics = {
            "prompt_tokens": tokens.get("input"),
            "completion_tokens": int(tokens.get("output") or 0)
            + int(tokens.get("thoughts") or 0)
            + int(tokens.get("tool") or 0),
            "cached_tokens": tokens.get("cached"),
        }
    return {
        "timestamp": ts,
        "source": "agent",
        "model_name": msg.get("model"),
        "message": _text(msg.get("content")),
        "reasoning_content": "\n".join(thoughts) or None,
        "tool_calls": calls or None,
        "observation": {"results": results} if results else None,
        "metrics": metrics,
        "extra": extra,
    }


def trajectory(path: Path) -> dict[str, Any]:
    doc = _load(path)
    steps = [message_step(m) for m in doc.get("messages") or [] if isinstance(m, dict)]
    models = [s["model_name"] for s in steps if s.get("model_name")]
    return atif.trajectory(
        steps,
        session_id=str(doc.get("sessionId") or Path(path).stem),
        agent_name="gemini-cli",
        model_name=models[0] if models else None,
    )


class GeminiReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        doc = _load(session.path)
        return {"started_at": doc.get("startTime")}

    def children(self, session: SessionRef) -> list[SessionRef]:
        return []

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        messages = [
            m for m in _load(session.path).get("messages") or [] if isinstance(m, dict)
        ]
        shipped = int(position.get("messages", 0))
        if shipped and (
            len(messages) < shipped
            or messages[shipped - 1].get("id") != position.get("last_id")
        ):
            raise SourceRewritten(
                f"{session.path.name}: message {shipped} is no longer {position.get('last_id')}"
            )
        for i in range(shipped, len(messages)):
            msg = messages[i]
            if not _settled(msg, is_last=i == len(messages) - 1):
                return
            yield Chunk(
                atif.step_rows(message_step(msg)),
                {"messages": i + 1, "last_id": msg.get("id")},
            )
