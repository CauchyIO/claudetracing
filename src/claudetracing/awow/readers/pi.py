"""Pi: ``~/.pi/agent/sessions/--<cwd>--/<ts>_<uuid>.jsonl`` (append-only, so a byte cursor).

Every line carries ``{type, id, parentId, timestamp}``: the session is a tree, and branching (``/tree``,
forks) adds siblings rather than rewriting lines. Harbor's Pi converter keeps only the current
root-to-leaf branch; here every entry ships, and each entry's first step points at its parent entry's
last step through ``parent_step_seq``, so abandoned branches stay in the record.

User and assistant messages go through the ATIF mapping (``atif.step_rows``); a ``toolResult`` message
is an ATIF observation result for the ``toolCall`` with the same id. Full bash output spills to the
OS temp directory (``details.fullOutputPath``, ``pi-bash-<hex>.log``) and is read from there only.
"""

from collections.abc import Iterator
import json
from pathlib import Path
import re
import tempfile
from typing import Any

from claudetracing.awow import atif
from claudetracing.awow.model import Chunk, Draft, SessionRef
from claudetracing.awow.readers import jsonl
from claudetracing.awow.readers.spill import resolve

HARNESS = "pi"
_SPILL_NAME = re.compile(r"pi-[a-z]+-[0-9a-f]+\.log")


def sessions_root() -> Path:
    return Path.home() / ".pi" / "agent" / "sessions"


def session_ref(path: Path) -> SessionRef:
    path = Path(path)
    header = jsonl.first_record(path) or {}
    key = header.get("id") if header.get("type") == "session" else None
    return SessionRef(HARNESS, str(key or path.stem), path)


def _usage_metrics(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    cache_read = int(usage.get("cacheRead") or 0)
    cost = usage.get("cost")
    return {
        "prompt_tokens": int(usage.get("input") or 0) + cache_read,
        "completion_tokens": usage.get("output"),
        "cached_tokens": cache_read,
        "cost_usd": cost.get("total") if isinstance(cost, dict) else cost,
        "extra": {"cache_write_tokens": usage.get("cacheWrite")},
    }


def atif_step(entry: dict[str, Any]) -> dict[str, Any] | None:
    """The ATIF step for a user, assistant or system message entry (None for tool results and
    non-message entries)."""
    message = entry.get("message") if entry.get("type") == "message" else None
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    extra = {"native_type": f"message:{role}", "native_id": entry.get("id")}
    ts = entry.get("timestamp")
    if role == "user":
        return {
            "timestamp": ts,
            "source": "user",
            "message": jsonl.text_of(message.get("content")),
            "extra": extra,
        }
    if role == "system":
        return {
            "timestamp": ts,
            "source": "system",
            "message": jsonl.text_of(message.get("content")),
            "extra": extra,
        }
    if role != "assistant":
        return None
    texts, thinking, calls = [], [], []
    for block in message.get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(block.get("text") or "")
        elif block.get("type") == "thinking":
            thinking.append(block.get("thinking") or "")
        elif block.get("type") == "toolCall":
            args = block.get("arguments")
            calls.append(
                {
                    "tool_call_id": str(block.get("id")),
                    "function_name": str(block.get("name") or "unknown"),
                    "arguments": args if isinstance(args, dict) else {"value": args},
                }
            )
    if message.get("errorMessage"):
        extra["is_error"] = True
        texts.append(str(message["errorMessage"]))
    return {
        "timestamp": ts,
        "source": "agent",
        "model_name": message.get("model"),
        "message": "\n".join(t for t in texts if t),
        "reasoning_content": "\n\n".join(t for t in thinking if t) or None,
        "tool_calls": calls or None,
        "metrics": _usage_metrics(message.get("usage")),
        "extra": extra,
    }


def observation(entry: dict[str, Any]) -> dict[str, Any] | None:
    """The ATIF observation result for a ``toolResult`` entry, with its spilled full output."""
    message = entry.get("message") if entry.get("type") == "message" else None
    if not isinstance(message, dict) or message.get("role") != "toolResult":
        return None
    content = jsonl.text_of(message.get("content"))
    extra: dict[str, Any] = {
        "tool_name": message.get("toolName"),
        "is_error": bool(message.get("isError")),
        "timestamp": entry.get("timestamp"),
    }
    details = jsonl.as_dict(message.get("details"))
    if details.get("fullOutputPath"):
        spill = resolve(
            str(details["fullOutputPath"]), Path(tempfile.gettempdir()), _SPILL_NAME
        )
        extra["spill"] = {"name": spill.name, "bytes": spill.size}
        if spill.text is not None:
            content = spill.text
        else:
            extra["truncation_reason"] = spill.reason
    return {
        "source_call_id": message.get("toolCallId"),
        "content": content,
        "extra": extra,
    }


def trajectory(path: Path) -> dict[str, Any]:
    """The whole session as one ATIF trajectory (tool results attached to the step that called)."""
    steps: list[dict[str, Any]] = []
    by_call: dict[str, dict[str, Any]] = {}
    header: dict[str, Any] = {}
    for entry, _ in jsonl.records(Path(path), {}):
        if entry.get("type") == "session":
            header = entry
            continue
        step = atif_step(entry)
        if step is not None:
            steps.append(step)
            for call in step.get("tool_calls") or []:
                by_call[call["tool_call_id"]] = step
            continue
        result = observation(entry)
        if result is not None:
            owner = by_call.get(str(result["source_call_id"]))
            if owner is not None:
                owner.setdefault("observation", {"results": []})["results"].append(
                    result
                )
            else:
                steps.append(
                    {
                        "timestamp": entry.get("timestamp"),
                        "source": "system",
                        "message": result["content"],
                        "extra": {"native_type": "orphan_tool_result"},
                    }
                )
    models = [s.get("model_name") for s in steps if s.get("model_name")]
    return atif.trajectory(
        steps,
        session_id=str(header.get("id") or Path(path).stem),
        agent_name="pi",
        agent_version=str(header.get("version") or "unknown"),
        model_name=models[0] if models else None,
        extra={"cwd": header.get("cwd")} if header.get("cwd") else None,
    )


class PiReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        header = jsonl.first_record(session.path) or {}
        return {
            "harness_version": str(header["version"])
            if header.get("version") is not None
            else None,
            "cwd": header.get("cwd"),
            "started_at": header.get("timestamp"),
        }

    def children(self, session: SessionRef) -> list[SessionRef]:
        return []

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        for entry, pos in jsonl.records(session.path, position):
            yield Chunk(self._drafts(entry), pos)

    def _drafts(self, entry: dict[str, Any]) -> list[Draft]:
        step = atif_step(entry)
        result = observation(entry) if step is None else None
        if step is not None:
            drafts = atif.step_rows(step)
        elif result is not None:
            drafts = [atif.observation_row(result, entry.get("timestamp"))]
        else:
            payload = {
                k: v
                for k, v in entry.items()
                if k not in ("id", "parentId", "timestamp", "type")
            }
            drafts = [
                Draft(
                    "system",
                    text=json.dumps(payload, ensure_ascii=False, sort_keys=True)
                    if payload
                    else None,
                    occurred_at=entry.get("timestamp"),
                    attributes={"native_type": str(entry.get("type"))},
                )
            ]
        entry_id, parent_id = entry.get("id"), entry.get("parentId")
        if entry_id:
            drafts[-1].refs = (*drafts[-1].refs, f"entry:{entry_id}")
        if parent_id:
            drafts[0].parent_ref = f"entry:{parent_id}"
        return drafts
