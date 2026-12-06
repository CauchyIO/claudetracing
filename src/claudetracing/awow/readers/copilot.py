"""GitHub Copilot CLI: the session event log the Stop hook names in ``transcript_path`` (append-only JSONL).

Events are ``{type, id, timestamp, parentId, data}``; the types and fields below are the ones
``claudetracing.copilot.convert_copilot_transcript`` already reads (``user.message``,
``assistant.message{content, reasoningText, toolRequests[{toolCallId, name, arguments}]}``,
``tool.execution_complete{toolCallId, result}``). No Copilot CLI session exists on the development
machine, so these are not re-verified against a captured log.

Subagents run inside the same log: events a subagent emits carry ``data.parentToolCallId``, the id of
the delegating tool call. Those steps get ``parent_step_seq`` pointing at that call, so the subagent's
work nests under it. A ``tool.execution_complete`` result prefers ``detailedContent`` (the full output)
over the truncated ``content`` the model saw.
"""

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

from claudetracing.awow.model import Chunk, Draft, SessionRef
from claudetracing.awow.readers import jsonl

HARNESS = "copilot"


def session_ref(path: Path) -> SessionRef:
    """The key comes from the path alone, so a hook and a later ``traces ship --path`` agree on it:
    ``session-state/<id>/events.jsonl`` is ``<id>``, any other log is its file stem."""
    path = Path(path)
    return SessionRef(
        HARNESS, path.parent.name if path.name == "events.jsonl" else path.stem, path
    )


class CopilotReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        first = jsonl.first_record(session.path) or {}
        data = jsonl.as_dict(first.get("data"))
        return {
            "harness_version": data.get("copilotVersion") or data.get("version"),
            "started_at": first.get("timestamp"),
        }

    def children(self, session: SessionRef) -> list[SessionRef]:
        return []

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        carry = dict(position.get("carry") or {})
        carry.setdefault("requested", [])
        for record, pos in jsonl.records(session.path, position):
            drafts = self._map(record, carry)
            parent_call = (record.get("data") or {}).get("parentToolCallId")
            if parent_call:
                for d in drafts:
                    d.attributes["parent_tool_call_id"] = parent_call
                drafts[0].parent_ref = str(parent_call)
            yield Chunk(drafts, {**pos, "carry": json.loads(json.dumps(carry))})

    def _map(self, rec: dict[str, Any], carry: dict[str, Any]) -> list[Draft]:
        etype = rec.get("type")
        ts = rec.get("timestamp")
        data = jsonl.as_dict(rec.get("data"))
        attrs: dict[str, Any] = {"native_type": etype}
        if etype == "user.message":
            return [
                Draft(
                    "user_prompt",
                    text=jsonl.text_of(data.get("content")),
                    occurred_at=ts,
                    attributes=attrs,
                )
            ]
        if etype == "assistant.message":
            model = data.get("model") or rec.get("model")
            drafts: list[Draft] = []
            if data.get("reasoningText"):
                drafts.append(
                    Draft(
                        "thinking",
                        text=str(data["reasoningText"]),
                        occurred_at=ts,
                        model=model,
                        attributes=dict(attrs),
                    )
                )
            if data.get("content"):
                drafts.append(
                    Draft(
                        "assistant_message",
                        text=jsonl.text_of(data["content"]),
                        occurred_at=ts,
                        model=model,
                        attributes=dict(attrs),
                    )
                )
            for req in data.get("toolRequests") or []:
                call_id = req.get("toolCallId")
                args = req.get("arguments")
                if call_id:
                    carry["requested"] = [*carry["requested"], call_id]
                drafts.append(
                    Draft(
                        "tool_call",
                        text=jsonl.dumps(args if args is not None else {}),
                        occurred_at=ts,
                        model=model,
                        tool_name=req.get("name"),
                        tool_use_id=call_id,
                        files_touched=jsonl.files_from_args(
                            args if not isinstance(args, str) else _maybe_json(args)
                        ),
                        attributes=dict(attrs),
                        refs=(str(call_id),) if call_id else (),
                    )
                )
            return drafts or [
                Draft(
                    "assistant_message", occurred_at=ts, model=model, attributes=attrs
                )
            ]
        if (
            etype == "tool.execution_start"
            and data.get("toolCallId") in carry["requested"]
        ):
            # The assistant.message already carried this call; the start event adds only its timing.
            carry["requested"] = [
                c for c in carry["requested"] if c != data.get("toolCallId")
            ]
            return [
                Draft(
                    "system",
                    occurred_at=ts,
                    tool_use_id=data.get("toolCallId"),
                    tool_name=data.get("toolName"),
                    attributes=attrs,
                )
            ]
        if etype == "tool.execution_start":
            args = data.get("arguments")
            return [
                Draft(
                    "tool_call",
                    text=jsonl.dumps(args if args is not None else {}),
                    occurred_at=ts,
                    tool_name=data.get("toolName"),
                    tool_use_id=data.get("toolCallId"),
                    attributes=attrs,
                    refs=(str(data["toolCallId"]),) if data.get("toolCallId") else (),
                )
            ]
        if etype == "tool.execution_complete":
            result = data.get("result")
            if isinstance(result, dict):
                text = result.get("detailedContent") or result.get("content")
                text = (
                    text
                    if isinstance(text, str)
                    else json.dumps(result, ensure_ascii=False, sort_keys=True)
                )
            else:
                text = (
                    jsonl.dumps(result)
                    if result is not None
                    else json.dumps(data, ensure_ascii=False)
                )
            failed = data.get("success") is False or bool(data.get("error"))
            if data.get("error"):
                text = (
                    f"{text}\n{jsonl.dumps(data['error'])}"
                    if text
                    else jsonl.dumps(data["error"])
                )
            return [
                Draft(
                    "tool_result",
                    text=text,
                    occurred_at=ts,
                    tool_name=data.get("toolName"),
                    tool_use_id=data.get("toolCallId"),
                    is_error=failed,
                    attributes=attrs,
                )
            ]
        if etype in ("subagent.started", "subagent.completed", "subagent.failed"):
            kind = "subagent_start" if etype == "subagent.started" else "subagent_end"
            call_id = data.get("toolCallId")
            return [
                Draft(
                    kind,
                    occurred_at=ts,
                    tool_use_id=call_id,
                    is_error=etype == "subagent.failed",
                    attributes={**attrs, "agent_name": data.get("agentName")},
                    parent_ref=str(call_id) if call_id else None,
                )
            ]
        if etype == "assistant.usage":
            return [
                Draft(
                    "system",
                    occurred_at=ts,
                    model=data.get("model"),
                    input_tokens=data.get("inputTokens"),
                    output_tokens=data.get("outputTokens"),
                    cache_read_tokens=data.get("cacheReadTokens"),
                    cache_write_tokens=data.get("cacheWriteTokens"),
                    attributes=attrs,
                )
            ]
        return [
            Draft(
                "system",
                text=json.dumps(data, ensure_ascii=False, sort_keys=True)
                if data
                else None,
                occurred_at=ts,
                attributes=attrs,
            )
        ]


def _maybe_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw
