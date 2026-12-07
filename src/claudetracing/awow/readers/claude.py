"""Claude Code: ``~/.claude*/projects/<cwd>/<session>.jsonl`` plus ``<session>/subagents`` and spills.

- One content block per assistant entry; entries of one API response share ``message.id`` and repeat
  its ``usage``, so usage is counted on the first entry of each ``message.id`` only.
- A spilled tool result names its file in ``toolUseResult.persistedOutputPath`` (Bash and most tools)
  or in the result text ("Output has been saved to ...", MCP tools); the full file replaces the 2 KB
  preview. Spills live in ``<session>/tool-results/``.
- Subagents are ``<session>/subagents/agent-<id>.jsonl``; their ``.meta.json`` carries the spawning
  ``toolUseId``, which becomes ``parent_step_seq`` on the child session.
- Every other entry type (attachments, queue operations, cost state, API request records, ...) ships
  as a ``system`` step with the record as its payload: nothing in the transcript is skipped.
"""

from collections.abc import Iterator
import json
from pathlib import Path
import re
from typing import Any

from claudetracing.awow.model import Chunk, Draft, ParentLink, SessionRef
from claudetracing.awow.readers import jsonl
from claudetracing.awow.readers.spill import resolve

HARNESS = "claude_code"
_SPILL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SPILL_IN_TEXT = re.compile(
    r"(?:Full output saved to|Output has been saved to):?\s+(\S+?/tool-results/[^\s/]+?)\.?(?:\s|$)"
)
_MCP = re.compile(r"mcp__(.+?)__(.+)")


def session_dir(path: Path) -> Path:
    """``<proj>/<session>/`` for a main transcript or for one of its subagent files."""
    if path.parent.name == "subagents":
        return path.parent.parent
    return path.with_suffix("")


def session_ref(path: Path) -> SessionRef:
    path = Path(path)
    if path.parent.name == "subagents":
        main_id = path.parent.parent.name
        agent_id = path.stem.removeprefix("agent-")
        meta = _subagent_meta(path)
        return SessionRef(
            HARNESS,
            f"{main_id}:{agent_id}",
            path,
            parent=ParentLink(HARNESS, main_id, ref=meta.get("toolUseId")),
            subagent_role=meta.get("agentType"),
        )
    return SessionRef(HARNESS, path.stem, path)


def _subagent_meta(path: Path) -> dict[str, Any]:
    meta_path = path.with_name(path.stem + ".meta.json")
    if not meta_path.exists():
        return {}
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _usage(message: dict[str, Any]) -> dict[str, int | None]:
    u = message.get("usage") or {}
    return {
        "input_tokens": u.get("input_tokens"),
        "output_tokens": u.get("output_tokens"),
        "cache_read_tokens": u.get("cache_read_input_tokens"),
        "cache_write_tokens": u.get("cache_creation_input_tokens"),
    }


class ClaudeReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        """Version, ``gitBranch``, ``cwd`` and start time from the first entry that records them; the
        commit and the remote are not in the transcript and come from ``provenance.complete``."""
        for record, _ in jsonl.records(session.path, {}):
            if record.get("cwd") or record.get("version"):
                return {
                    "harness_version": record.get("version"),
                    # Claude Code writes "" outside a git checkout and "HEAD" when detached.
                    "git_branch": record.get("gitBranch")
                    if record.get("gitBranch") not in ("", "HEAD")
                    else None,
                    "cwd": record.get("cwd"),
                    "started_at": record.get("timestamp"),
                }
        return {}

    def children(self, session: SessionRef) -> list[SessionRef]:
        if session.path.parent.name == "subagents":
            return []
        found = sorted(
            (session_dir(session.path) / "subagents").glob("agent-*.jsonl"),
            key=lambda p: (_subagent_meta(p).get("spawnDepth") or 0, p.name),
        )
        return [session_ref(p) for p in found]

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        carry = dict(position.get("carry") or {})
        spill_root = session_dir(session.path) / "tool-results"
        for record, pos in jsonl.records(session.path, position):
            drafts = self._map(record, carry, spill_root)
            yield Chunk(drafts, {**pos, "carry": dict(carry)})

    def _map(
        self, rec: dict[str, Any], carry: dict[str, Any], spill_root: Path
    ) -> list[Draft]:
        kind = rec.get("type")
        ts = rec.get("timestamp")
        message = rec.get("message") if isinstance(rec.get("message"), dict) else None
        if kind == "assistant" and message:
            return self._assistant(rec, message, carry, ts)
        if kind == "user" and message:
            return self._user(rec, message, ts, spill_root)
        if kind == "system":
            return [
                Draft(
                    "system",
                    text=rec.get("content")
                    if isinstance(rec.get("content"), str)
                    else json.dumps(rec),
                    occurred_at=ts,
                    attributes={"native_type": "system", "subtype": rec.get("subtype")},
                )
            ]
        return [
            Draft(
                "system",
                text=json.dumps(rec, ensure_ascii=False, sort_keys=True),
                occurred_at=ts,
                attributes={"native_type": str(kind)},
            )
        ]

    def _assistant(
        self,
        rec: dict[str, Any],
        message: dict[str, Any],
        carry: dict[str, Any],
        ts: str | None,
    ) -> list[Draft]:
        model = message.get("model")
        model = None if not model or str(model).startswith("<") else str(model)
        drafts: list[Draft] = []
        content = message.get("content")
        blocks = (
            content
            if isinstance(content, list)
            else [{"type": "text", "text": content}]
        )
        for block in blocks:
            btype = block.get("type") if isinstance(block, dict) else None
            if btype == "tool_use":
                name = str(block.get("name") or "")
                args = block.get("input")
                mcp = _MCP.fullmatch(name)
                drafts.append(
                    Draft(
                        "tool_call",
                        text=jsonl.dumps(args),
                        occurred_at=ts,
                        model=model,
                        tool_name=name,
                        tool_use_id=block.get("id"),
                        mcp_server=mcp.group(1) if mcp else None,
                        skill_name=args.get("skill")
                        if name == "Skill" and isinstance(args, dict)
                        else None,
                        files_touched=jsonl.files_from_args(args),
                        refs=(str(block["id"]),) if block.get("id") else (),
                    )
                )
            elif btype in ("thinking", "redacted_thinking"):
                drafts.append(
                    Draft(
                        "thinking",
                        text=block.get("thinking"),
                        occurred_at=ts,
                        model=model,
                        attributes={"redacted": btype == "redacted_thinking"},
                    )
                )
            else:
                drafts.append(
                    Draft(
                        "assistant_message",
                        text=jsonl.text_of([block]),
                        occurred_at=ts,
                        model=model,
                    )
                )
        if not drafts:
            drafts.append(Draft("assistant_message", occurred_at=ts, model=model))
        msg_id = message.get("id")
        if msg_id and msg_id != carry.get("usage_message_id"):
            carry["usage_message_id"] = msg_id
            for key, value in _usage(message).items():
                setattr(drafts[0], key, value)
        if rec.get("isSidechain") or rec.get("agentId"):
            for d in drafts:
                d.attributes.setdefault("agent_id", rec.get("agentId"))
        return drafts

    def _user(
        self,
        rec: dict[str, Any],
        message: dict[str, Any],
        ts: str | None,
        spill_root: Path,
    ) -> list[Draft]:
        content = message.get("content")
        attrs = {
            k: rec[k]
            for k in ("isMeta", "isCompactSummary", "turnOrigin", "promptSource")
            if rec.get(k) is not None
        }
        if not isinstance(content, list):
            return [
                Draft(
                    "user_prompt",
                    text=jsonl.text_of(content),
                    occurred_at=ts,
                    attributes=attrs,
                )
            ]
        drafts: list[Draft] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                drafts.append(self._tool_result(rec, block, ts, spill_root))
            else:
                drafts.append(
                    Draft(
                        "user_prompt",
                        text=jsonl.text_of([block]),
                        occurred_at=ts,
                        attributes=dict(attrs),
                    )
                )
        return drafts or [Draft("user_prompt", occurred_at=ts, attributes=attrs)]

    def _tool_result(
        self,
        rec: dict[str, Any],
        block: dict[str, Any],
        ts: str | None,
        spill_root: Path,
    ) -> Draft:
        text = jsonl.text_of(block.get("content"))
        result = rec.get("toolUseResult")
        spill_ref = (
            result.get("persistedOutputPath") if isinstance(result, dict) else None
        )
        if not spill_ref:
            found = _SPILL_IN_TEXT.search(text)
            spill_ref = found.group(1) if found else None
        draft = Draft(
            "tool_result",
            text=text,
            occurred_at=ts,
            tool_use_id=block.get("tool_use_id"),
            is_error=bool(block.get("is_error")),
        )
        if isinstance(result, dict):
            if isinstance(result.get("totalDurationMs"), int):
                draft.duration_ms = result["totalDurationMs"]
            if result.get("agentId"):
                draft.attributes["subagent_id"] = result["agentId"]
            if result.get("interrupted"):
                draft.attributes["interrupted"] = True
        if spill_ref:
            spill = resolve(str(spill_ref), spill_root, _SPILL_NAME)
            draft.attributes["spill"] = {"name": spill.name, "bytes": spill.size}
            if spill.text is not None:
                draft.text = spill.text
            else:
                draft.truncation_reason = spill.reason
        return draft
