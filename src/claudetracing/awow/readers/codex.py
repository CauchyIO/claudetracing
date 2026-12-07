"""Codex CLI / exec / Desktop rollouts: ``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-<ts>-<thread>.jsonl``.

Records are ``{timestamp, type, ordinal, payload}``. Decisions taken from real rollouts (cli 0.169 to
0.174):

- ``response_item`` carries the conversation (messages, reasoning summaries, function and custom tool
  calls paired by ``call_id``). ``event_msg.item_completed`` items of type ``AgentMessage``,
  ``UserMessage`` and ``Reasoning`` repeat those response items and are not shipped twice.
- ``item_completed`` ``CommandExecution`` / ``McpToolCall`` / ``FileChange`` are the commands a code-mode
  ``exec`` call ran. They carry the untruncated ``aggregated_output`` and ``exit_code`` and ship as nested
  tool steps whose ``parent_step_seq`` is the enclosing ``exec`` call.
- ``token_count.info.last_token_usage`` is the per-response usage; ``token_usage_record.usage`` repeats it
  and ships without token columns, so tokens are counted once.
- ``session_meta.id`` is the thread; ``session_meta.session_id`` (0.174) is the root thread of its tree.
  A spawned child declares its parent in ``source.subagent.thread_spawn.parent_thread_id``; an internal
  reviewer (``source.subagent.other == "guardian"``) and a forked thread name it in the top-level
  ``parent_thread_id``. The parent announces a spawned child in ``SubAgentActivity{kind: started, id:
  <spawn call_id>, agent_thread_id}``; nothing in the parent names a reviewer. Items a child inherited from
  its parent's history (``ordinal < subagent_history_start_ordinal``) are flagged ``is_copied_context``.
- Every child of a thread is found again on every ship from Codex's thread index (``state_<n>.sqlite``:
  ``thread_spawn_edges`` for spawned children, ``threads`` rows of subagent sources for reviewers), so a
  child that keeps running after the parent's announcement was shipped is still followed.
"""

from collections.abc import Iterator
from contextlib import closing
from functools import lru_cache
import json
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any

from claudetracing.awow.model import Chunk, Draft, ParentLink, SessionRef
from claudetracing.awow.provenance import clean_url
from claudetracing.awow.readers import jsonl
from claudetracing.codex import codex_home, codex_state_db

HARNESS = "codex"
_logger = logging.getLogger(__name__)
_THREAD = re.compile(
    r"rollout-.+?-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.jsonl"
)
_MCP = re.compile(r"mcp__(.+?)__(.+)")
_DUPLICATE_ITEMS = {"AgentMessage", "UserMessage", "Reasoning"}
_META_LINKS = (
    "session_id",
    "parent_thread_id",
    "forked_from_id",
    "originator",
    "thread_source",
    "agent_role",
    "agent_nickname",
    "agent_path",
)


def find_rollout(thread_id: str) -> Path | None:
    """The rollout of ``thread_id`` under ``$CODEX_HOME/sessions`` (or ``archived_sessions``)."""
    home = codex_home()
    matches = sorted(
        (home / "sessions").glob(f"*/*/*/rollout-*-{thread_id}.jsonl")
    ) or sorted((home / "archived_sessions").glob(f"**/rollout-*-{thread_id}.jsonl"))
    return matches[-1] if matches else None


def _spawn(meta: dict[str, Any]) -> dict[str, Any]:
    source = meta.get("source")
    sub = source.get("subagent") if isinstance(source, dict) else None
    spawn = sub.get("thread_spawn") if isinstance(sub, dict) else None
    return spawn if isinstance(spawn, dict) else {}


def _parent_thread(meta: dict[str, Any]) -> str | None:
    spawn = _spawn(meta)
    if spawn.get("parent_thread_id"):
        return str(spawn["parent_thread_id"])
    return str(meta["parent_thread_id"]) if meta.get("parent_thread_id") else None


def _role(meta: dict[str, Any]) -> str | None:
    """A child's role: its ``agent_role``, else the internal subagent kind (``guardian``), else its
    ``thread_source``. Upstream hooks report a role-less spawned child as ``default``."""
    spawn = _spawn(meta)
    role = meta.get("agent_role") or spawn.get("agent_role")
    if role:
        return str(role)
    source = meta.get("source")
    sub = source.get("subagent") if isinstance(source, dict) else None
    if isinstance(sub, dict) and isinstance(sub.get("other"), str):
        return sub["other"]
    if isinstance(sub, str):
        return sub
    if spawn:
        return "default"
    return str(meta["thread_source"]) if meta.get("thread_source") else None


def _meta(path: Path) -> dict[str, Any]:
    first = jsonl.first_record(path) or {}
    meta = first.get("payload") if first.get("type") == "session_meta" else None
    return meta if isinstance(meta, dict) else {}


def session_ref(path: Path, *, parent_ref: str | None = None) -> SessionRef:
    """A rollout's session; ``parent_ref`` is the parent's spawn call id when the parent announced it."""
    path = Path(path)
    meta = _meta(path)
    found = _THREAD.fullmatch(path.name)
    thread_id = str(meta.get("id") or (found.group(1) if found else path.stem))
    parent = _parent_thread(meta)
    return SessionRef(
        HARNESS,
        thread_id,
        path,
        parent=ParentLink(HARNESS, parent, ref=parent_ref) if parent else None,
        subagent_role=_role(meta) if parent else None,
    )


def _duration_ms(value: Any) -> int | None:
    if isinstance(value, dict) and "secs" in value:
        return int(value["secs"]) * 1000 + int(value.get("nanos", 0)) // 1_000_000
    return None


def _state_rows(sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    """Rows from Codex's thread index, or [] when this Codex keeps none. A schema this reader does not
    know is logged with its path and leaves only the children the rollout itself announces."""
    db = codex_state_db()
    if db is None:
        return []
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
            return con.execute(sql, params).fetchall()
    except sqlite3.OperationalError as e:
        _logger.warning(
            "Codex thread index %s cannot answer %r (%s): only children the rollout announces ship",
            db,
            sql,
            e,
        )
        return []


def indexed_children(thread_id: str) -> list[SessionRef]:
    """Children of ``thread_id`` in Codex's thread index: spawned threads from ``thread_spawn_edges``,
    then reviewer threads (subagent sources the parent never announces) whose own ``session_meta`` names
    ``thread_id`` as parent."""
    found: list[SessionRef] = []
    for (rollout,) in _state_rows(
        "SELECT t.rollout_path FROM thread_spawn_edges e JOIN threads t ON t.id = e.child_thread_id "
        "WHERE e.parent_thread_id = ? ORDER BY t.created_at_ms, t.id",
        (thread_id,),
    ):
        if rollout and Path(rollout).exists():
            found.append(session_ref(Path(rollout)))
    parent = _state_rows(
        "SELECT cwd, created_at_ms FROM threads WHERE id = ?", (thread_id,)
    )
    if not parent:
        return found
    cwd, created = parent[0]
    for (rollout,) in _state_rows(
        "SELECT rollout_path FROM threads WHERE source LIKE '{\"subagent\":%' "
        "AND source NOT LIKE '%\"thread_spawn\"%' AND cwd = ? AND created_at_ms >= ? "
        "ORDER BY created_at_ms, id",
        (cwd, created or 0),
    ):
        path = Path(rollout) if rollout else None
        if path is not None and path.exists() and _declared_parent(path) == thread_id:
            found.append(session_ref(path))
    return found


@lru_cache(maxsize=None)
def _declared_parent(path: Path) -> str | None:
    """The parent a rollout's first line names (written once at thread start, so cached per process:
    one ship run asks this for every reviewer candidate of every stream in the tree)."""
    return _parent_thread(_meta(path))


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
            "repo_url": clean_url(git.get("repository_url")),
            "cwd": payload.get("cwd"),
            "started_at": payload.get("timestamp"),
            "originator": payload.get("originator"),
        }

    def children(self, session: SessionRef) -> list[SessionRef]:
        return indexed_children(session.native_key)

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
            attrs = {k: payload.get(k) for k in _META_LINKS if payload.get(k)}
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
                    child = session_ref(path, parent_ref=item_id)
                    if child.parent is None:
                        # A rollout without its session_meta yet: the announcement is the link.
                        child = SessionRef(
                            HARNESS,
                            str(child_id),
                            path,
                            parent=ParentLink(HARNESS, session.native_key, ref=item_id),
                            subagent_role="default",
                        )
                    children.append(child)
            return [draft], children
        return [
            Draft(
                "system",
                text=json.dumps(item, ensure_ascii=False, sort_keys=True),
                occurred_at=ts,
                attributes={"native_type": f"item_completed:{itype}"},
            )
        ], []
