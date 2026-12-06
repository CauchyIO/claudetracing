"""What a harness reader hands the shipper: drafts (unscrubbed steps) grouped per source record."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

# trace.step kinds (design `trace.step.kind` CHECK constraint)
STEP_KINDS = frozenset(
    {
        "system",
        "user_prompt",
        "assistant_message",
        "thinking",
        "tool_call",
        "tool_result",
        "subagent_start",
        "subagent_end",
        "error",
        "legacy_turn",
    }
)

# uc_traces payload class per kind; key material anywhere upgrades a step to `secret_bearing`.
PAYLOAD_CLASS = {
    "system": "prompt_payload",
    "user_prompt": "prompt_payload",
    "assistant_message": "prompt_payload",
    "thinking": "prompt_payload",
    "tool_call": "tool_payload",
    "tool_result": "tool_payload",
    "subagent_start": "structural",
    "subagent_end": "structural",
    "error": "metadata",
    "legacy_turn": "prompt_payload",
}


@dataclass
class Draft:
    """One future ``trace.step``. ``text`` is the raw payload; the shipper scrubs it and decides inline
    versus blob. ``refs`` name this step for later ``parent_step_seq`` lookups (a tool_use id, a Pi entry
    id); ``parent_ref`` names the step it hangs off (Pi's branching tree)."""

    kind: str
    text: str | None = None
    occurred_at: str | None = None
    model: str | None = None
    tool_name: str | None = None
    tool_use_id: str | None = None
    mcp_server: str | None = None
    skill_name: str | None = None
    files_touched: list[str] = field(default_factory=list)
    exit_code: int | None = None
    is_error: bool = False
    duration_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    truncation_reason: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    refs: tuple[str, ...] = ()
    parent_ref: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in STEP_KINDS:
            raise ValueError(f"unknown step kind {self.kind!r}")


@dataclass(frozen=True)
class ParentLink:
    """Native correlation to the session that spawned this one."""

    harness: str
    native_key: str
    ref: str | None = (
        None  # the parent's step ref (e.g. the Task tool_use id) -> parent_step_seq
    )


@dataclass(frozen=True)
class SessionRef:
    harness: str
    native_key: str
    path: Path
    parent: ParentLink | None = None
    subagent_role: str | None = None


@dataclass
class Chunk:
    """The drafts of one source record and the cursor position just after it (batch boundaries fall
    only between chunks, so a record is never half shipped)."""

    drafts: list[Draft]
    position: dict[str, Any]
    children: list[SessionRef] = field(default_factory=list)


class Reader(Protocol):
    """A harness reader. ``meta`` is a cheap provenance peek (version, branch, cwd, start time) used at
    registration; ``read`` yields one chunk per source record after ``position``; ``children`` lists
    child sessions stored beside it."""

    def meta(self, session: SessionRef) -> dict[str, Any]: ...

    def read(
        self, session: SessionRef, position: dict[str, Any]
    ) -> Iterable[Chunk]: ...

    def children(self, session: SessionRef) -> list[SessionRef]:
        """Child sessions found next to the session (Claude Code's ``subagents/``), beyond those the
        records announce in ``Chunk.children``."""
        ...


class SourceRewritten(Exception):
    """The source no longer extends what was shipped (truncated, replaced or edited in place)."""


class UnknownRecord(Exception):
    """A record the reader cannot interpret; the stream halts visibly rather than skip it (R13)."""
