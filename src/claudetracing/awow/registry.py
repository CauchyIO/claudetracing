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


def session_from_hook(agent: str, payload: dict[str, Any]) -> SessionRef | None:
    """The session a harness hook is reporting on (None when the payload names no transcript)."""
    if agent == "claude":
        path = payload.get("transcript_path")
        return claude.session_ref(Path(path)) if path and Path(path).exists() else None
    if agent == "copilot":
        path = payload.get("transcript_path")
        if not path or not Path(path).exists():
            return None
        return copilot.session_ref(Path(path))
    if agent == "agy":
        path = payload.get("transcriptPath") or payload.get("transcript_path")
        return agy.session_ref(Path(path)) if path and Path(path).exists() else None
    if agent == "codex":
        thread = payload.get("thread-id") or payload.get("thread_id")
        found = codex.find_rollout(str(thread)) if thread else None
        return codex.session_ref(found) if found else None
    raise ValueError(f"agent {agent!r} has no hook")


def hook_project_root(agent: str, payload: dict[str, Any]) -> Path:
    if agent == "agy":
        workspaces = payload.get("workspacePaths") or []
        if workspaces and isinstance(workspaces, list):
            return Path(str(workspaces[0])).resolve()
    cwd = payload.get("cwd")
    return Path(str(cwd)).resolve() if cwd else Path.cwd().resolve()


def _within(cwd: Any, root: Path) -> bool:
    if not cwd:
        return False
    path = Path(str(cwd)).resolve()
    return path == root or root in path.parents


def _claude_projects() -> list[Path]:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return [Path(base) / "projects"] if base else [Path.home() / ".claude" / "projects"]


def discover(agent: str, project_root: Path) -> list[SessionRef]:
    """Local sessions of ``agent`` whose working directory is ``project_root`` or below it."""
    root = Path(project_root).resolve()
    if agent == "claude":
        encoded = re.sub(r"[^A-Za-z0-9]", "-", str(root))
        found = []
        for projects in _claude_projects():
            for d in projects.glob(f"{encoded}*") if projects.exists() else []:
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
        history = agy.brain_root().parent / "history.jsonl"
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
