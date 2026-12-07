"""Which reader serves which agent, and how a hook payload or a project maps to session refs."""

from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from claudetracing.awow.model import Reader, SessionRef
from claudetracing.awow.readers import (
    agy,
    claude,
    codex,
    copilot,
    gemini,
    jsonl,
    opencode,
    pi,
)
from claudetracing.awow.readers.agy import AgyReader
from claudetracing.awow.readers.claude import ClaudeReader
from claudetracing.awow.readers.codex import CodexReader
from claudetracing.awow.readers.copilot import CopilotReader
from claudetracing.awow.readers.gemini import GeminiReader
from claudetracing.awow.readers.opencode import OpenCodeReader
from claudetracing.awow.readers.pi import PiReader

# The committed per-project endpoint config (``claudetracing.awow.endpoint.config_path``).
ENDPOINT_CONFIG = Path(".claudetracing") / "endpoint.json"

# CLI agent name -> harness name stored on the trace
AGENT_HARNESS = {
    "claude": claude.HARNESS,
    "codex": codex.HARNESS,
    "copilot": copilot.HARNESS,
    "agy": agy.HARNESS,
    "opencode": opencode.HARNESS,
    "pi": pi.HARNESS,
    "gemini": gemini.HARNESS,
}
# Agents whose ship hook is installed for the user, not the project: it fires in projects that never
# configured an endpoint.
USER_SCOPED_HOOKS = ("codex",)
HOOKED_AGENTS = (
    "claude",
    "codex",
    "copilot",
    "agy",
)  # agents `traces init` installs a hook for
SWEPT_AGENTS = (
    "opencode",
    "pi",
    "gemini",
)  # agents shipped by `traces ship` sweeps only


def readers() -> dict[str, Reader]:
    return {
        claude.HARNESS: ClaudeReader(),
        codex.HARNESS: CodexReader(),
        copilot.HARNESS: CopilotReader(),
        agy.HARNESS: AgyReader(),
        opencode.HARNESS: OpenCodeReader(),
        pi.HARNESS: PiReader(),
        gemini.HARNESS: GeminiReader(),
    }


def session_from_path(agent: str, path: Path) -> SessionRef:
    """A session ref for one local session file (an OpenCode session is ``<db>#<session id>``)."""
    if agent == "claude":
        return claude.session_ref(path)
    if agent == "codex":
        return codex.session_ref(path)
    if agent == "copilot":
        return copilot.session_ref(path)
    if agent == "agy":
        return agy.session_ref(path)
    if agent == "pi":
        return pi.session_ref(path)
    if agent == "gemini":
        return gemini.session_ref(path)
    if agent == "opencode":
        db, _, session_id = str(path).rpartition("#")
        if not session_id.startswith("ses_"):
            raise ValueError(
                "an OpenCode session is addressed as <opencode.db>#<ses_id> or ses_<id>"
            )
        return opencode.session_ref(session_id, Path(db) if db else None)
    raise ValueError(f"unknown agent {agent!r}")


def _existing(path: Any) -> Path | None:
    return Path(str(path)) if path and Path(str(path)).exists() else None


def _codex_from_hook(payload: dict[str, Any]) -> list[SessionRef]:
    """Codex names its rollouts two ways.

    ``hooks.json`` handlers get a JSON object on stdin (``rust-v0.174.0`` command input schemas):
    ``SessionStart`` / ``Stop`` / ``SessionEnd`` carry the thread's own ``transcript_path``;
    ``SubagentStop`` carries the parent's ``transcript_path`` (null for a hosted child) and the child's
    ``agent_transcript_path``, so the parent ships first and the child after it. ``transcript_path`` is
    null when the thread is not stored locally; ``session_id`` is the root thread, which for a root is the
    thread itself. The legacy ``notify`` program gets ``{"type": "agent-turn-complete", "thread-id",
    "turn-id", "cwd", "client", "input-messages", "last-assistant-message"}`` as its last argument.
    """
    sessions: list[SessionRef] = []
    for key in ("transcript_path", "agent_transcript_path"):
        path = _existing(payload.get(key))
        if path is not None:
            sessions.append(codex.session_ref(path))
    if sessions:
        return _with_codex_ancestors(sessions)
    thread = (
        payload.get("thread-id")
        or payload.get("thread_id")
        or (
            payload.get("session_id")
            if payload.get("hook_event_name") != "SubagentStop"
            else payload.get("agent_id")
        )
    )
    found = codex.find_rollout(str(thread)) if thread else None
    return _with_codex_ancestors([codex.session_ref(found)]) if found else []


def _with_codex_ancestors(sessions: list[SessionRef]) -> list[SessionRef]:
    """``sessions`` preceded by every ancestor whose rollout is on this machine, root first. The door
    registers a child only under a registered parent, and a nested child (or a hosted one, whose
    ``transcript_path`` is null) can finish before any hook has shipped its parent."""
    chain: list[SessionRef] = []
    seen = {s.native_key for s in sessions}
    link = sessions[0].parent
    while link is not None and link.native_key not in seen:
        path = codex.find_rollout(link.native_key)
        if path is None:
            break
        parent = codex.session_ref(path)
        chain.insert(0, parent)
        seen.add(parent.native_key)
        link = parent.parent
    return chain + sessions


def sessions_from_hook(agent: str, payload: dict[str, Any]) -> list[SessionRef]:
    """The sessions a harness hook reports on, parents before children ([] when the payload names no
    transcript on this machine)."""
    if agent == "claude":
        path = _existing(payload.get("transcript_path"))
        return [claude.session_ref(path)] if path else []
    if agent == "copilot":
        path = _existing(payload.get("transcript_path"))
        return [copilot.session_ref(path)] if path else []
    if agent == "agy":
        path = _existing(
            payload.get("transcriptPath") or payload.get("transcript_path")
        )
        return [agy.session_ref(path)] if path else []
    if agent == "codex":
        return _codex_from_hook(payload)
    raise ValueError(f"agent {agent!r} has no hook")


def hook_cwd(agent: str, payload: dict[str, Any]) -> Path:
    if agent == "agy":
        workspaces = payload.get("workspacePaths") or []
        if workspaces and isinstance(workspaces, list):
            return Path(str(workspaces[0])).resolve()
    cwd = payload.get("cwd")
    return Path(str(cwd)).resolve() if cwd else Path.cwd().resolve()


def hook_project_root(agent: str, payload: dict[str, Any]) -> Path:
    """The project a hook fires in: the nearest directory at or above the hook's ``cwd`` that holds a
    ``.claudetracing/endpoint.json`` (a user-level Codex hook fires in every subdirectory), else ``cwd``."""
    cwd = hook_cwd(agent, payload)
    for candidate in (cwd, *cwd.parents):
        if (candidate / ENDPOINT_CONFIG).is_file():
            return candidate
    return cwd


def _within(cwd: Any, root: Path) -> bool:
    if not cwd:
        return False
    path = Path(str(cwd)).resolve()
    return path == root or root in path.parents


def claude_config_roots() -> list[Path]:
    """Every Claude Code config root on this machine: ``$CLAUDE_CONFIG_DIR`` first, then ``~/.claude``,
    then the per-account roots ``~/.claude-<account>`` and ``~/.claude-accounts/<account>`` that
    multi-account setups point ``CLAUDE_CONFIG_DIR`` at (a session lives in exactly one of them)."""
    home = Path.home()
    candidates = [
        *(
            [Path(os.environ["CLAUDE_CONFIG_DIR"])]
            if os.environ.get("CLAUDE_CONFIG_DIR")
            else []
        ),
        home / ".claude",
        *sorted(p for p in home.glob(".claude-*") if p.is_dir()),
        *sorted(p for p in (home / ".claude-accounts").glob("*") if p.is_dir()),
    ]
    seen: set[Path] = set()
    roots = []
    for root in candidates:
        resolved = root.expanduser().resolve()
        if resolved not in seen and (resolved / "projects").is_dir():
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _claude_projects() -> list[Path]:
    return [root / "projects" for root in claude_config_roots()]


def discover(agent: str, project_root: Path) -> list[SessionRef]:
    """Local sessions of ``agent`` whose working directory is ``project_root`` or below it."""
    root = Path(project_root).resolve()
    if agent == "claude":
        encoded = re.sub(r"[^A-Za-z0-9]", "-", str(root))
        found = []
        for projects in _claude_projects():
            for d in projects.glob(f"{encoded}*"):
                for f in sorted(d.glob("*.jsonl")):
                    first = next(
                        (r for r, _ in jsonl.records(f, {}) if r.get("cwd")), None
                    )
                    if first and _within(first["cwd"], root):
                        found.append(claude.session_ref(f))
        return found
    if agent == "codex":
        found = []
        for f in sorted(
            (codex.codex_home() / "sessions").glob("*/*/*/rollout-*.jsonl")
        ):
            first = jsonl.first_record(f) or {}
            payload = first.get("payload") or {}
            if first.get("type") == "session_meta" and _within(
                payload.get("cwd"), root
            ):
                ref = codex.session_ref(f)
                if ref.parent is None:  # children ship with their parents
                    found.append(ref)
        return found
    if agent == "agy":
        found = []
        history = agy.history_path()
        if history.exists():
            seen: set[str] = set()
            for entry, _ in jsonl.records(history, {}):
                conv = entry.get("conversationId")
                if conv and conv not in seen and _within(entry.get("workspace"), root):
                    seen.add(conv)
                    log = (
                        agy.brain_root()
                        / conv
                        / ".system_generated"
                        / "logs"
                        / "transcript_full.jsonl"
                    )
                    if log.exists():
                        found.append(agy.session_ref(log))
        return found
    if agent == "pi":
        found = []
        for f in (
            sorted(pi.sessions_root().glob("*/*.jsonl"))
            if pi.sessions_root().exists()
            else []
        ):
            header = jsonl.first_record(f) or {}
            if header.get("type") == "session" and _within(header.get("cwd"), root):
                found.append(pi.session_ref(f))
        return found
    if agent == "opencode":
        db = opencode.database()
        if not db.exists():
            return []
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
            rows = con.execute(
                "SELECT id, directory FROM session WHERE parent_id IS NULL"
            ).fetchall()
        return [
            opencode.session_ref(sid, db)
            for sid, directory in rows
            if _within(directory, root)
        ]
    if agent == "gemini":
        chats = gemini.chats_dir(root)
        return (
            [gemini.session_ref(f) for f in sorted(chats.glob("session-*.json"))]
            if chats.exists()
            else []
        )
    if agent == "copilot":
        return []  # Copilot names its transcript only to its hook; there is no store to sweep
    raise ValueError(f"unknown agent {agent!r}")


def atif_export(agent: str, ref: str) -> dict[str, Any]:
    """One session as an ATIF v1.8 trajectory (OpenCode, Pi, Gemini CLI)."""
    if agent == "pi":
        return pi.trajectory(Path(ref))
    if agent == "gemini":
        return gemini.trajectory(Path(ref))
    if agent == "opencode":
        db, _, session_id = ref.rpartition("#")
        return opencode.trajectory(session_id, Path(db) if db else None)
    raise ValueError(f"ATIF export covers opencode, pi and gemini, not {agent!r}")
