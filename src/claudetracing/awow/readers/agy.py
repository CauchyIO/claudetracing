"""Antigravity (agy): ``~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/``.

- ``logs/transcript_full.jsonl`` is the complete, append-only step log (``logs/transcript.jsonl`` cuts
  fields inline). Steps that stay ``RUNNING`` (background commands) are never rewritten, and a
  ``step_index`` can appear on more than one line, so the byte cursor is safe and results pair by index.
- ``tool_calls`` carry no ids. A ``PLANNER_RESPONSE`` at step ``k`` with ``N`` calls is answered by the
  ``GENERIC`` steps ``k+1 .. k+N``; the call id is synthesized as ``agy-<k>-<i>``.
- A truncated tool output names its full file: ``steps/<n>/output.txt`` under the conversation.
- ``invoke_subagent``'s output reports the child's ``conversationId``; the child conversation ships as a
  child session of the call.
"""

from collections.abc import Iterator
import json
from pathlib import Path
import re
from typing import Any

from claudetracing.awow.model import Chunk, Draft, ParentLink, SessionRef
from claudetracing.awow.readers import jsonl
from claudetracing.awow.readers.spill import resolve

HARNESS = "antigravity"
_SPILL_IN_TEXT = re.compile(r"file://(\S+?/\.system_generated/steps/\d+/output\.txt)")
_SPILL_NAME = re.compile(r"output\.txt")
_SUBAGENT = re.compile(
    r"Created the following subagent:\s*(\{.*?\})\s*$", re.DOTALL | re.MULTILINE
)


def brain_root() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


def history_path() -> Path:
    """Antigravity's prompt history: one ``{display, timestamp, workspace, conversationId}`` per prompt."""
    return brain_root().parent / "history.jsonl"


def workspace_of(conversation: str) -> str | None:
    """The workspace a conversation ran in, from its first prompt in ``history.jsonl`` (the transcript
    itself records no working directory)."""
    history = history_path()
    if not history.exists():
        return None
    for entry, _ in jsonl.records(history, {}):
        if entry.get("conversationId") == conversation and entry.get("workspace"):
            return str(entry["workspace"])
    return None


def transcript_for(path: Path) -> Path:
    """The complete log for a hook's ``transcriptPath`` (which may name the truncated one)."""
    full = path.with_name("transcript_full.jsonl")
    return full if full.exists() else path


def conversation_dir(path: Path) -> Path:
    return path.parents[2]  # brain/<conversation>/.system_generated/logs/<file>


def session_ref(path: Path, parent: ParentLink | None = None) -> SessionRef:
    path = transcript_for(Path(path))
    return SessionRef(HARNESS, conversation_dir(path).name, path, parent=parent)


class AgyReader:
    harness = HARNESS

    def meta(self, session: SessionRef) -> dict[str, Any]:
        first = jsonl.first_record(session.path) or {}
        return {
            "started_at": first.get("created_at"),
            # A subagent conversation has no prompt of its own in the history: it ran in its parent's.
            "cwd": workspace_of(session.native_key)
            or (workspace_of(session.parent.native_key) if session.parent else None),
        }

    def children(self, session: SessionRef) -> list[SessionRef]:
        return []

    def read(self, session: SessionRef, position: dict[str, Any]) -> Iterator[Chunk]:
        carry = dict(position.get("carry") or {})
        conv = conversation_dir(session.path)
        for record, pos in jsonl.records(session.path, position):
            drafts, children = self._map(record, carry, conv, session)
            yield Chunk(
                drafts, {**pos, "carry": json.loads(json.dumps(carry))}, children
            )

    def _map(
        self,
        step: dict[str, Any],
        carry: dict[str, Any],
        conv: Path,
        session: SessionRef,
    ) -> tuple[list[Draft], list[SessionRef]]:
        stype = step.get("type")
        index = step.get("step_index")
        ts = step.get("created_at")
        attrs = {
            "native_type": stype,
            "step_index": index,
            "status": step.get("status"),
        }
        if stype == "USER_INPUT":
            return [
                Draft(
                    "user_prompt",
                    text=jsonl.text_of(step.get("content")),
                    occurred_at=ts,
                    attributes=attrs,
                )
            ], []
        if stype == "PLANNER_RESPONSE":
            return self._planner(step, carry, ts, attrs), []
        if stype == "GENERIC":
            return self._generic(step, carry, ts, attrs, conv, session)
        kind = "error" if step.get("status") == "ERROR" else "system"
        return [
            Draft(
                kind,
                text=jsonl.text_of(step.get("content")) or None,
                occurred_at=ts,
                is_error=kind == "error",
                attributes=attrs,
            )
        ], []

    def _planner(
        self,
        step: dict[str, Any],
        carry: dict[str, Any],
        ts: str | None,
        attrs: dict[str, Any],
    ) -> list[Draft]:
        model = step.get("model")
        index = step.get("step_index")
        drafts: list[Draft] = []
        if step.get("thinking"):
            drafts.append(
                Draft(
                    "thinking",
                    text=str(step["thinking"]),
                    occurred_at=ts,
                    model=model,
                    attributes=dict(attrs),
                )
            )
        if step.get("content"):
            drafts.append(
                Draft(
                    "assistant_message",
                    text=jsonl.text_of(step["content"]),
                    occurred_at=ts,
                    model=model,
                    attributes=dict(attrs),
                )
            )
        calls: list[list[str]] = []
        for i, call in enumerate(step.get("tool_calls") or []):
            call_id = str(call.get("id") or f"agy-{index}-{i}")
            name = str(call.get("name") or "unknown")
            args = (
                call.get("args")
                if call.get("args") is not None
                else call.get("arguments")
            )
            calls.append([call_id, name])
            drafts.append(
                Draft(
                    "tool_call",
                    text=jsonl.dumps(args if args is not None else {}),
                    occurred_at=ts,
                    model=model,
                    tool_name=name,
                    tool_use_id=call_id,
                    files_touched=jsonl.files_from_args(args),
                    attributes=dict(attrs),
                    refs=(call_id,),
                )
            )
        carry["planner"] = index
        carry["calls"] = calls
        if not drafts:
            drafts.append(
                Draft(
                    "assistant_message",
                    occurred_at=ts,
                    model=model,
                    attributes=dict(attrs),
                )
            )
        drafts[0].input_tokens = step.get("input_tokens")
        drafts[0].output_tokens = step.get("output_tokens")
        drafts[0].cache_read_tokens = step.get("cache_read_tokens")
        return drafts

    def _generic(
        self,
        step: dict[str, Any],
        carry: dict[str, Any],
        ts: str | None,
        attrs: dict[str, Any],
        conv: Path,
        session: SessionRef,
    ) -> tuple[list[Draft], list[SessionRef]]:
        call_id = name = None
        planner, calls = carry.get("planner"), carry.get("calls") or []
        index = step.get("step_index")
        if (
            isinstance(planner, int)
            and isinstance(index, int)
            and 0 <= index - planner - 1 < len(calls)
        ):
            call_id, name = calls[index - planner - 1]
        text = jsonl.text_of(step.get("content"))
        draft = Draft(
            "tool_result",
            text=text,
            occurred_at=ts,
            tool_name=name,
            tool_use_id=call_id,
            is_error=step.get("status") == "ERROR",
            attributes=attrs,
        )
        spill = _SPILL_IN_TEXT.search(text)
        if spill:
            # The spill of step n lives in steps/<n>/ of this conversation and nowhere else.
            root = conv / ".system_generated" / "steps" / str(index)
            resolved = resolve(spill.group(1), root, _SPILL_NAME)
            draft.attributes["spill"] = {
                "name": f"steps/{index}/output.txt",
                "bytes": resolved.size,
            }
            if resolved.text is not None:
                draft.text = resolved.text
            else:
                draft.truncation_reason = resolved.reason
        children: list[SessionRef] = []
        created = _SUBAGENT.search(text) if name == "invoke_subagent" else None
        if created:
            child_id = json.loads(created.group(1)).get("conversationId")
            if child_id:
                draft.attributes["subagent_conversation_id"] = child_id
                child_log = (
                    brain_root()
                    / str(child_id)
                    / ".system_generated"
                    / "logs"
                    / "transcript_full.jsonl"
                )
                child_log = (
                    child_log
                    if child_log.exists()
                    else child_log.with_name("transcript.jsonl")
                )
                if child_log.exists():
                    children.append(
                        session_ref(
                            child_log,
                            ParentLink(HARNESS, session.native_key, ref=call_id),
                        )
                    )
        return [draft], children
