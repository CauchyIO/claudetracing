"""Session provenance (``cwd``, ``repo_url``, ``git_branch``, ``git_sha``) completed from the git checkout.

A harness records what it knows: Codex writes ``session_meta.git`` at session start, Claude Code stamps
``gitBranch`` on each entry, Antigravity records neither. The rest is read from git as it stood when the
session started, not from today's checkout, because registration keeps the first value it is given and a
sweep may ship a session long after it ran:

- ``git_sha`` is ``HEAD@{<started_at>}``: the HEAD reflog entry in force at the session's start. When the
  reflog does not reach back that far the commit is unknown and stays unset.
- ``git_branch`` is the branch the reflog says HEAD was on then (the last ``checkout: moving from A to B``
  at or before the start, else the ``A`` of the first checkout after it, else the current branch).
- ``repo_url`` is the ``origin`` remote with any ``user:token@`` stripped.

A ``cwd`` that is gone, is not a git checkout, or a machine without git leaves the fields unset.
"""

from datetime import datetime
import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

_logger = logging.getLogger(__name__)

GIT_FIELDS = ("repo_url", "git_branch", "git_sha")
_CHECKOUT = re.compile(r"^checkout: moving from (\S+) to (\S+)$")
_REFLOG_TIME = re.compile(r"@\{(\d+)\}$")
_SHA = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")


def clean_url(url: str | None) -> str | None:
    """A git remote without any ``user:token@`` credentials."""
    if not url:
        return None
    return re.sub(r"^([a-z+]+://)[^@/]+@", r"\1", str(url))


def _git(cwd: Path, *args: str) -> str | None:
    """stdout of ``git -C cwd args`` when it succeeds; None when git answers non-zero (no remote, no
    reflog, not a checkout), which is an absent fact rather than an error."""
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _epoch(at: str | None) -> int | None:
    if not at:
        return None
    return int(datetime.fromisoformat(str(at).replace("Z", "+00:00")).timestamp())


def _reflog(cwd: Path) -> list[tuple[int, str, str]]:
    """HEAD's reflog, newest first, as ``(unix time, sha after the move, subject)``."""
    out = _git(cwd, "log", "-g", "--date=unix", "--format=%gd%x09%H%x09%gs", "HEAD")
    entries = []
    for line in (out or "").splitlines():
        selector, _, rest = line.partition("\t")
        sha, _, subject = rest.partition("\t")
        found = _REFLOG_TIME.search(selector)
        if found and sha:
            entries.append((int(found.group(1)), sha, subject))
    return entries


def _branch_name(name: str | None) -> str | None:
    """A branch, or None for a detached HEAD (git logs the commit id instead of a name)."""
    return None if not name or _SHA.match(name) else name


def head_at(cwd: Path, at: str | None) -> tuple[str | None, str | None]:
    """``(git_sha, git_branch)`` of the checkout at ``cwd`` as it stood at ``at`` (ISO time)."""
    current_branch = (_git(cwd, "symbolic-ref", "--short", "-q", "HEAD") or "").strip()
    when = _epoch(at)
    entries = _reflog(cwd)
    if when is None or not entries:
        # No start time, or a reflog with nothing in it: HEAD has not moved since the clone.
        sha = (_git(cwd, "rev-parse", "--verify", "-q", "HEAD") or "").strip()
        return sha or None, current_branch or None

    before = [e for e in entries if e[0] <= when]
    sha = before[0][1] if before else None
    branch: str | None = None
    for _, _, subject in before:
        moved = _CHECKOUT.match(subject)
        if moved:
            branch = _branch_name(moved.group(2))
            break
    else:
        later = [e for e in reversed(entries) if e[0] > when]
        moved = next(
            (m for m in (_CHECKOUT.match(s) for _, _, s in later) if m is not None),
            None,
        )
        branch = _branch_name(moved.group(1)) if moved else current_branch or None
    return sha, branch


def git_provenance(cwd: str | None, at: str | None) -> dict[str, str]:
    """``repo_url`` / ``git_branch`` / ``git_sha`` for the checkout at ``cwd`` at time ``at``."""
    if not cwd or not Path(cwd).is_dir():
        return {}
    if shutil.which("git") is None:
        _logger.warning("git is not on PATH: no repo_url/git_sha for %s", cwd)
        return {}
    path = Path(cwd)
    if (_git(path, "rev-parse", "--is-inside-work-tree") or "").strip() != "true":
        return {}  # not a checkout, or inside a .git directory
    found: dict[str, str] = {}
    url = clean_url((_git(path, "remote", "get-url", "origin") or "").strip())
    if url:
        found["repo_url"] = url
    sha, branch = head_at(path, at)
    if sha:
        found["git_sha"] = sha
    if branch:
        found["git_branch"] = branch
    return found


def complete(meta: dict[str, Any]) -> dict[str, Any]:
    """``meta`` with missing git fields filled from the checkout at its ``cwd`` (native values win)."""
    if all(meta.get(k) for k in GIT_FIELDS):
        return meta
    filled = git_provenance(meta.get("cwd"), meta.get("started_at"))
    return {
        **meta,
        **{k: v for k, v in filled.items() if not meta.get(k)},
    }
