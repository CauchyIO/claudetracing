"""Codex CLI / exec / Desktop rollouts: ``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-<ts>-<thread>.jsonl``.

Records are ``{timestamp, type, payload}``. Decisions taken from real rollouts (cli 0.169):

- ``response_item`` carries the conversation (messages, reasoning summaries, function and custom tool
  calls paired by ``call_id``). ``event_msg.item_completed`` items of type ``AgentMessage``,
  ``UserMessage`` and ``Reasoning`` repeat those response items and are not shipped twice.
- ``item_completed`` ``CommandExecution`` / ``McpToolCall`` / ``FileChange`` are the commands a code-mode
  ``exec`` call ran. They carry the untruncated ``aggregated_output`` and ``exit_code`` and ship as nested
  tool steps whose ``parent_step_seq`` is the enclosing ``exec`` call.
- ``token_count.info.last_token_usage`` is the per-response usage; ``token_usage_record.usage`` repeats it
  and ships without token columns, so tokens are counted once.
- A spawned child declares its parent in ``session_meta.source.subagent.thread_spawn.parent_thread_id``;
  the parent announces it in ``SubAgentActivity{kind: started, id: <spawn call_id>, agent_thread_id}``.
  Items a child inherited from its parent's history are flagged ``is_copied_context``.
"""

from collections.abc import Iterator
import json
from pathlib import Path
import re
from typing import Any

from claudetracing.awow.model import Chunk, Draft, ParentLink, SessionRef
from claudetracing.awow.readers import jsonl
from claudetracing.codex import codex_home

HARNESS = "codex"
_THREAD = re.compile(
    r"rollout-.+?-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.jsonl"
)
_MCP = re.compile(r"mcp__(.+?)__(.+)")
_DUPLICATE_ITEMS = {"AgentMessage", "UserMessage", "Reasoning"}


def find_rollout(thread_id: str) -> Path | None:
    matches = sorted(
        (codex_home() / "sessions").glob(f"*/*/*/rollout-*-{thread_id}.jsonl")
    )
    return matches[-1] if matches else None


def _parent_thread(meta: dict[str, Any]) -> str | None:
    source = meta.get("source")
    if isinstance(source, dict):
        spawn = (source.get("subagent") or {}).get("thread_spawn")
        if isinstance(spawn, dict) and spawn.get("parent_thread_id"):
            return str(spawn["parent_thread_id"])
    return str(meta["parent_thread_id"]) if meta.get("parent_thread_id") else None


def session_ref(path: Path) -> SessionRef:
    path = Path(path)
    first = jsonl.first_record(path) or {}
    meta = first.get("payload") if first.get("type") == "session_meta" else {}
    meta = meta if isinstance(meta, dict) else {}
    found = _THREAD.fullmatch(path.name)
    thread_id = str(meta.get("id") or (found.group(1) if found else path.stem))
    parent = _parent_thread(meta)
    return SessionRef(
        HARNESS,
        thread_id,
        path,
        parent=ParentLink(HARNESS, parent) if parent else None,
        subagent_role=(meta.get("agent_role") or meta.get("thread_source"))
        if parent
        else None,
    )


def _clean_url(url: str | None) -> str | None:
    """A git remote without any ``user:token@`` credentials."""
    if not url:
        return None
    return re.sub(r"^([a-z+]+://)[^@/]+@", r"\1", str(url))


def _duration_ms(value: Any) -> int | None:
    if isinstance(value, dict) and "secs" in value:
        return int(value["secs"]) * 1000 + int(value.get("nanos", 0)) // 1_000_000
    return None


class CodexReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        first = jsonl.first_record(session.path) or {}
        payload = first.get("payload") if first.get("type") == "session_meta" else None
        if not isinstance(payload, dict):
            return {}
        git = payload.get("git") or {}
        return {
            "harness_version": payload.get("cli_version"),
            "git_branch": git.get("branch"),
            "git_sha": git.get("commit_hash"),
            "repo_url": _clean_url(git.get("repository_url")),
            "cwd": payload.get("cwd"),
            "started_at": payload.get("timestamp"),
            "originator": payload.get("originator"),
        }

    def children(self, session: SessionRef) -> list[SessionRef]:
        return []

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        carry = dict(position.get("carry") or {})
        carry.setdefault("calls", {})
        for record, pos in jsonl.records(session.path, position):
            drafts, children = self._map(record, carry, session)
            yield Chunk(
                drafts, {**pos, "carry": json.loads(json.dumps(carry))}, children
            )

    def _map(
        self, rec: dict[str, Any], carry: dict[str, Any], session: SessionRef
    ) -> tuple[list[Draft], list[SessionRef]]:
        rtype = rec.get("type")
        payload = jsonl.as_dict(rec.get("payload"))
        ts = rec.get("timestamp")
        ptype = payload.get("type")
        if rtype == "session_meta":
            own = not carry.get("seen_meta")
            carry["seen_meta"] = True
            if own and payload.get("subagent_history_start_ordinal") is not None:
                carry["history_start"] = payload["subagent_history_start_ordinal"]
            base = payload.get("base_instructions")
            text = base.get("text") if isinstance(base, dict) else base
            attrs = {
                k: payload.get(k)
                for k in (
                    "originator",
                    "thread_source",
                    "agent_role",
                    "agent_nickname",
                    "agent_path",
                )
                if payload.get(k)
            }
            attrs["native_type"] = "session_meta" if own else "parent_session_meta"
            return [
                Draft("system", text=text or None, occurred_at=ts, attributes=attrs)
            ], []
        if rtype == "turn_context":
            carry["model"] = payload.get("model")
            return [
                Draft(
                    "system",
                    occurred_at=ts,
                    model=payload.get("model"),
                    attributes={
                        "native_type": "turn_context",
                        "turn_id": payload.get("turn_id"),
                        "effort": payload.get("effort"),
                    },
                )
            ], []
        if rtype == "response_item":
            return self._response_item(rec, payload, carry, ts), []
        if rtype == "event_msg" and ptype == "item_completed":
            return self._item(payload.get("item") or {}, carry, ts, session)
        if rtype == "event_msg" and ptype == "token_count":
            usage = (payload.get("info") or {}).get("last_token_usage") or {}
            if not usage:
                return [
                    Draft(
                        "system",
                        occurred_at=ts,
                        attributes={"native_type": "token_count"},
                    )
                ], []
            cached = int(usage.get("cached_input_tokens") or 0)
            return [
                Draft(
                    "system",
                    occurred_at=ts,
                    model=carry.get("model"),
                    input_tokens=max(int(usage.get("input_tokens") or 0) - cached, 0),
                    output_tokens=usage.get("output_tokens"),
                    cache_read_tokens=cached,
                    cache_write_tokens=usage.get("cache_write_input_tokens"),
                    attributes={
                        "native_type": "token_count",
                        "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
                    },
                )
            ], []
        if rtype == "event_msg" and ptype == "turn_aborted":
            return [
                Draft(
                    "error",
                    text=json.dumps(payload),
                    occurred_at=ts,
                    is_error=True,
                    attributes={"native_type": "turn_aborted"},
                )
            ], []
        native = f"{rtype}:{ptype}" if ptype else str(rtype)
        return [
            Draft(
                "system",
                text=json.dumps(payload, ensure_ascii=False, sort_keys=True)
                if payload
                else None,
                occurred_at=ts,
                attributes={"native_type": native},
            )
        ], []

    @staticmethod
    def _copied(rec: dict[str, Any], carry: dict[str, Any]) -> bool:
        """An item a spawned child inherited from its parent's history (already shipped there)."""
        if (rec.get("metadata") or {}).get("inherited_user_message"):
            return True
        start = carry.get("history_start")
        return (
            start is not None
            and isinstance(rec.get("ordinal"), int)
            and rec["ordinal"] < start
        )

    def _response_item(
        self,
        rec: dict[str, Any],
        p: dict[str, Any],
        carry: dict[str, Any],
        ts: str | None,
    ) -> list[Draft]:
        attrs: dict[str, Any] = (
            {"is_copied_context": True} if self._copied(rec, carry) else {}
        )
        model = carry.get("model")
        ptype = p.get("type")
        if ptype == "message":
            kind = {"user": "user_prompt", "assistant": "assistant_message"}.get(
                p.get("role"), "system"
            )
            if p.get("phase"):
                attrs["phase"] = p["phase"]
            return [
                Draft(
                    kind,
                    text=jsonl.text_of(p.get("content")),
                    occurred_at=ts,
                    model=model if kind == "assistant_message" else None,
                    attributes=attrs,
                )
            ]
        if ptype == "reasoning":
            summary = "\n".join(
                s.get("text", "") for s in p.get("summary") or [] if isinstance(s, dict)
            )
            attrs["encrypted_content"] = bool(p.get("encrypted_content"))
            return [
                Draft(
                    "thinking",
                    text=summary or None,
                    occurred_at=ts,
                    model=model,
                    attributes=attrs,
                )
            ]
        if ptype in ("function_call", "custom_tool_call"):
            call_id, name = p.get("call_id"), str(p.get("name") or "")
            raw = p.get("arguments") if ptype == "function_call" else p.get("input")
            try:
                args = (
                    json.loads(raw)
                    if isinstance(raw, str) and ptype == "function_call"
                    else raw
                )
            except json.JSONDecodeError:
                args = raw
            if call_id:
                carry["calls"][call_id] = name
            if ptype == "custom_tool_call" and name == "exec":
                carry["exec"] = call_id
            if p.get("namespace"):
                attrs["namespace"] = p["namespace"]
            mcp = _MCP.fullmatch(name)
            return [
                Draft(
                    "tool_call",
                    text=jsonl.dumps(raw if raw is not None else ""),
                    occurred_at=ts,
                    model=model,
                    tool_name=name,
                    tool_use_id=call_id,
                    mcp_server=mcp.group(1) if mcp else None,
                    files_touched=jsonl.files_from_args(args),
                    attributes=attrs,
                    refs=(call_id,) if call_id else (),
                )
            ]
        if ptype in ("function_call_output", "custom_tool_call_output"):
            call_id = p.get("call_id")
            if call_id and call_id == carry.get("exec"):
                carry["exec"] = None
            output = p.get("output")
            return [
                Draft(
                    "tool_result",
                    text=output if isinstance(output, str) else jsonl.text_of(output),
                    occurred_at=ts,
                    tool_name=carry["calls"].pop(call_id, None) if call_id else None,
                    tool_use_id=call_id,
                    attributes=attrs,
                )
            ]
        if ptype == "agent_message":
            attrs.update({"author": p.get("author"), "recipient": p.get("recipient")})
            return [
                Draft(
                    "assistant_message",
                    text=jsonl.text_of(p.get("content")),
                    occurred_at=ts,
                    model=model,
                    attributes=attrs,
                )
            ]
        attrs["native_type"] = f"response_item:{ptype}"
        return [
            Draft(
                "system",
                text=json.dumps(p, ensure_ascii=False, sort_keys=True),
                occurred_at=ts,
                attributes=attrs,
            )
        ]

    def _item(
        self,
        item: dict[str, Any],
        carry: dict[str, Any],
        ts: str | None,
        session: SessionRef,
    ) -> tuple[list[Draft], list[SessionRef]]:
        itype = item.get("type")
        if itype in _DUPLICATE_ITEMS:
            return [], []
        item_id = item.get("id")
        parent = carry.get("exec")
        if itype == "CommandExecution":
            command = item.get("command")
            return [
                Draft(
                    "tool_call",
                    text=" ".join(command)
                    if isinstance(command, list)
                    else jsonl.dumps(command),
                    occurred_at=ts,
                    tool_name="exec_command",
                    tool_use_id=item_id,
                    attributes={"native_type": itype, "cwd": item.get("cwd")},
                    refs=(item_id,) if item_id else (),
                    parent_ref=parent,
                ),
                Draft(
                    "tool_result",
                    text=item.get("aggregated_output"),
                    occurred_at=ts,
                    tool_name="exec_command",
                    tool_use_id=item_id,
                    exit_code=item.get("exit_code"),
                    is_error=item.get("exit_code") not in (0, None),
                    duration_ms=_duration_ms(item.get("duration")),
                    attributes={"native_type": itype, "status": item.get("status")},
                ),
            ], []
        if itype == "McpToolCall":
            result = item.get("result") or {}
            return [
                Draft(
                    "tool_call",
                    text=jsonl.dumps(item.get("arguments")),
                    occurred_at=ts,
                    tool_name=item.get("tool"),
                    tool_use_id=item_id,
                    mcp_server=item.get("server"),
                    files_touched=jsonl.files_from_args(item.get("arguments")),
                    attributes={"native_type": itype},
                    refs=(item_id,) if item_id else (),
                    parent_ref=parent,
                ),
                Draft(
                    "tool_result",
                    text=jsonl.text_of(result.get("content"))
                    if isinstance(result, dict)
                    else jsonl.dumps(result),
                    occurred_at=ts,
                    tool_name=item.get("tool"),
                    tool_use_id=item_id,
                    mcp_server=item.get("server"),
                    is_error=bool(isinstance(result, dict) and result.get("isError")),
                    duration_ms=_duration_ms(item.get("duration")),
                    attributes={"native_type": itype},
                ),
            ], []
        if itype == "FileChange":
            changes = item.get("changes")
            files = list(changes) if isinstance(changes, dict) else []
            return [
                Draft(
                    "tool_result",
                    text=json.dumps(
                        {
                            "changes": changes,
                            "stdout": item.get("stdout"),
                            "stderr": item.get("stderr"),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    occurred_at=ts,
                    tool_name="apply_patch",
                    tool_use_id=item_id,
                    files_touched=files,
                    is_error=item.get("status") not in ("completed", None),
                    attributes={"native_type": itype, "status": item.get("status")},
                    parent_ref=parent,
                )
            ], []
        if itype == "SubAgentActivity":
            kind = {"started": "subagent_start", "completed": "subagent_end"}.get(
                item.get("kind"), "system"
            )
            child_id = item.get("agent_thread_id")
            draft = Draft(
                kind,
                occurred_at=ts,
                model=item.get("model"),
                tool_use_id=item_id,
                attributes={
                    "native_type": itype,
                    "activity": item.get("kind"),
                    "agent_thread_id": child_id,
                    "agent_path": item.get("agent_path"),
                },
                parent_ref=item_id,
            )
            children: list[SessionRef] = []
            if item.get("kind") == "started" and child_id:
                path = find_rollout(str(child_id))
                if path is not None:
                    children.append(
                        SessionRef(
                            HARNESS,
                            str(child_id),
                            path,
                            parent=ParentLink(HARNESS, session.native_key, ref=item_id),
                            subagent_role=item.get("agent_path"),
                        )
                    )
            return [draft], children
        return [
            Draft(
                "system",
                text=json.dumps(item, ensure_ascii=False, sort_keys=True),
                occurred_at=ts,
                attributes={"native_type": f"item_completed:{itype}"},
            )
        ], []
