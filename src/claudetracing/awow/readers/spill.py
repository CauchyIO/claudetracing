"""Resolve a harness's spilled tool output (the full text behind a truncated preview).

A transcript names its spill file by path, and a transcript is untrusted input: a path to
``~/.ssh/id_ed25519`` must never be read and shipped. Each harness therefore passes the one directory
its spills live in and the file-name shape they use. The file must sit directly under that root (after
resolving the root's own symlinks), must not itself be a symlink (``O_NOFOLLOW``), and must be a regular
file. Anything else is refused and the step keeps the harness's preview with a ``truncation_reason``.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
from urllib.parse import unquote, urlparse


@dataclass(frozen=True)
class Spill:
    text: str | None  # None when the file is not UTF-8 text
    size: int
    name: str
    reason: str | None  # why the full output is not on the step, if it is not


def _as_path(ref: str) -> Path:
    if ref.startswith("file://"):
        return Path(unquote(urlparse(ref).path))
    return Path(ref)


def resolve(ref: str, root: Path, name_pattern: re.Pattern[str]) -> Spill:
    """Read one spill file named by ``ref`` (an absolute path or ``file://`` URI) under ``root``."""
    path = _as_path(ref)
    name = path.name
    if not name_pattern.fullmatch(name):
        return Spill(None, 0, name, "spill_name_refused")
    try:
        real_root = root.resolve(strict=True)
        parent = path.parent.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        return Spill(None, 0, name, "spill_missing")
    if parent != real_root:
        return Spill(None, 0, name, "spill_outside_root")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(parent / name, flags)
    except FileNotFoundError:
        return Spill(None, 0, name, "spill_missing")
    except OSError as e:  # ELOOP: the file itself is a symlink
        return Spill(None, 0, name, f"spill_refused:{e.strerror}")
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode):
            return Spill(None, 0, name, "spill_not_regular_file")
        data = f.read()
    try:
        return Spill(data.decode("utf-8"), len(data), name, None)
    except UnicodeDecodeError:
        return Spill(None, len(data), name, "binary_spill_not_shipped")
