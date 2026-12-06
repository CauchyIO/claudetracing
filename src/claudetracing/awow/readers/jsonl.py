"""Byte cursors over append-only JSONL transcripts.

A position is ``{"offset": n, "anchor_sha": ..., "anchor_len": k, "carry": {...}}``: the byte offset just
after the last shipped record, plus the SHA-256 of that record's bytes. Resuming re-reads those ``k``
bytes; if they changed or the file is now shorter, the file was replaced or rewritten and the stream
starts a new generation (``SourceRewritten``) instead of splicing unrelated bytes onto old steps.
``carry`` is the reader's small cross-record state (open tool calls, last message id), kept in the
position so a rewind to any committed position resumes exactly.
"""

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
from typing import Any

from claudetracing.awow.model import SourceRewritten, UnknownRecord


def records(
    path: Path, position: dict[str, Any]
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield ``(record, position_after)`` for each complete line after ``position``.

    A last line without its newline is still being written and is left for the next run.
    """
    offset = int(position.get("offset", 0))
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        if offset > size:
            raise SourceRewritten(
                f"{path.name} is {size} bytes but the cursor is at {offset}"
            )
        if offset:
            anchor_len = int(position["anchor_len"])
            f.seek(offset - anchor_len)
            if hashlib.sha256(f.read(anchor_len)).hexdigest() != position["anchor_sha"]:
                raise SourceRewritten(
                    f"{path.name}: the bytes before offset {offset} changed"
                )
        f.seek(offset)
        while True:
            line = f.readline()
            if not line.endswith(b"\n"):
                return
            start, offset = offset, offset + len(line)
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise UnknownRecord(
                    f"{path.name} byte {start}: not a JSON record ({e})"
                ) from e
            if not isinstance(record, dict):
                raise UnknownRecord(
                    f"{path.name} byte {start}: a JSON {type(record).__name__}, not an object"
                )
            yield (
                record,
                {
                    "offset": offset,
                    "anchor_sha": hashlib.sha256(line).hexdigest(),
                    "anchor_len": len(line),
                },
            )


def as_dict(value: Any) -> dict[str, Any]:
    """``value`` if it is a JSON object, else an empty one (records are untrusted JSON)."""
    return value if isinstance(value, dict) else {}


def first_record(path: Path) -> dict[str, Any] | None:
    """The first JSON object in a JSONL file, or None if it has no complete line yet."""
    for record, _ in records(path, {}):
        return record
    return None


def text_of(content: Any) -> str:
    """Flatten a content value (string, or a list of ``{"type": "text", "text": ...}`` blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif block.get("type") in ("image", "input_image"):
                    parts.append("[image]")
                else:
                    parts.append(json.dumps(block, ensure_ascii=False, sort_keys=True))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def dumps(value: Any) -> str:
    """Tool arguments as the payload text: compact JSON, no ASCII escaping (escapes would trip the
    scrubber's encoded-material rule on every non-ASCII character)."""
    return (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )


FILE_ARG_KEYS = (
    "file_path",
    "path",
    "notebook_path",
    "filePath",
    "absolute_path",
    "TargetFile",
    "filename",
)


def files_from_args(args: Any) -> list[str]:
    """Paths a tool call names directly (Read/Edit/Write and their equivalents across harnesses)."""
    if not isinstance(args, dict):
        return []
    found = [
        str(args[k]) for k in FILE_ARG_KEYS if isinstance(args.get(k), str) and args[k]
    ]
    for key in ("paths", "files"):
        if isinstance(args.get(key), list):
            found += [str(p) for p in args[key] if isinstance(p, str)]
    return found
