"""Durable local cursor journal for the AWOW shipper (design R03, R13, R14).

One SQLite file per user (``$XDG_STATE_HOME/claudetracing/awow-journal.sqlite``, mode 0600) records,
per endpoint and stream:

- ``stream``: the trace identity, generation, committed ``next_seq`` and source ``position`` (a byte
  offset for append-only JSONL, a step watermark for snapshot stores);
- ``pending``: each batch envelope written *before* it is sent, under its ``operation_id``. A run that
  dies after the door committed but before the receipt arrived replays the same envelope and gets the
  saved receipt back; nothing is resent under a new identity;
- ``step_ref``: native ids (tool_use ids, Pi entry ids) to committed ``seq``, for ``parent_step_seq``;
- ``blob``: payloads already stored per root tree, so a repeated system prompt is uploaded once.

Positions also travel to the server inside every receipt, so after a standby failover the server's
``next_seq`` and ``position`` say exactly where to re-read the source from.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stream (
    endpoint        TEXT NOT NULL,
    trace_id        TEXT NOT NULL,
    harness         TEXT NOT NULL,
    native_key      TEXT NOT NULL,
    path            TEXT NOT NULL,
    root_id         TEXT NOT NULL,
    parent_id       TEXT,
    parent_step_seq INTEGER,
    generation      TEXT NOT NULL,
    stream_id       TEXT,
    next_seq        INTEGER NOT NULL DEFAULT 0,
    position        TEXT NOT NULL DEFAULT '{}',
    sealed          INTEGER NOT NULL DEFAULT 0,
    halted          TEXT,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (endpoint, trace_id)
);
CREATE TABLE IF NOT EXISTS pending (
    endpoint      TEXT NOT NULL,
    trace_id      TEXT NOT NULL,
    operation_id  TEXT NOT NULL,
    generation    TEXT NOT NULL,
    first_seq     INTEGER NOT NULL,
    next_seq      INTEGER NOT NULL,
    prev_position TEXT NOT NULL,
    next_position TEXT NOT NULL,
    seal          INTEGER NOT NULL,
    refs          TEXT NOT NULL,
    envelope      BLOB NOT NULL,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (endpoint, trace_id, operation_id)
);
CREATE TABLE IF NOT EXISTS step_ref (
    endpoint TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    ref      TEXT NOT NULL,
    seq      INTEGER NOT NULL,
    PRIMARY KEY (endpoint, trace_id, ref)
);
CREATE INDEX IF NOT EXISTS step_ref_by_ref ON step_ref (endpoint, ref);
CREATE TABLE IF NOT EXISTS blob (
    endpoint TEXT NOT NULL,
    root_id  TEXT NOT NULL,
    sha256   TEXT NOT NULL,
    ref      TEXT NOT NULL,
    PRIMARY KEY (endpoint, root_id, sha256)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "claudetracing"


@dataclass
class StreamRow:
    endpoint: str
    trace_id: str
    harness: str
    native_key: str
    path: str
    root_id: str
    parent_id: str | None
    parent_step_seq: int | None
    generation: str
    stream_id: str | None = None
    next_seq: int = 0
    position: dict[str, Any] = field(default_factory=dict)
    sealed: bool = False
    halted: str | None = None


@dataclass
class PendingOp:
    operation_id: str
    generation: str
    first_seq: int
    next_seq: int
    prev_position: dict[str, Any]
    next_position: dict[str, Any]
    seal: bool
    refs: dict[str, int]
    envelope: bytes


class Journal:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_state_dir() / "awow-journal.sqlite"
        # Owner-only: the journal and its -wal/-shm siblings hold scrubbed batches awaiting receipts.
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fresh = not self.path.exists()
        self._db = sqlite3.connect(self.path, isolation_level=None)
        if fresh:
            os.chmod(self.path, 0o600)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    @contextmanager
    def stream_lock(self, trace_id: str) -> Iterator[None]:
        """Serialize shippers of one stream (a hook and a sweep may race); other streams run freely."""
        lock_dir = self.path.parent / "awow-locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with open(lock_dir / f"{trace_id}.lock", "a+b") as handle:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    # ---- streams ---------------------------------------------------------------------------------
    def stream(self, endpoint: str, trace_id: str) -> StreamRow | None:
        row = self._db.execute(
            "SELECT endpoint, trace_id, harness, native_key, path, root_id, parent_id, parent_step_seq, "
            "generation, stream_id, next_seq, position, sealed, halted FROM stream "
            "WHERE endpoint = ? AND trace_id = ?",
            (endpoint, trace_id),
        ).fetchone()
        if row is None:
            return None
        return StreamRow(
            endpoint=row[0],
            trace_id=row[1],
            harness=row[2],
            native_key=row[3],
            path=row[4],
            root_id=row[5],
            parent_id=row[6],
            parent_step_seq=row[7],
            generation=row[8],
            stream_id=row[9],
            next_seq=row[10],
            position=json.loads(row[11]),
            sealed=bool(row[12]),
            halted=row[13],
        )

    def save_stream(self, s: StreamRow) -> None:
        with self._tx() as db:
            db.execute(
                "INSERT INTO stream (endpoint, trace_id, harness, native_key, path, root_id, parent_id, "
                "parent_step_seq, generation, stream_id, next_seq, position, sealed, halted, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (endpoint, trace_id) DO UPDATE SET harness = excluded.harness, "
                "native_key = excluded.native_key, path = excluded.path, root_id = excluded.root_id, "
                "parent_id = excluded.parent_id, parent_step_seq = excluded.parent_step_seq, "
                "generation = excluded.generation, stream_id = excluded.stream_id, "
                "next_seq = excluded.next_seq, position = excluded.position, sealed = excluded.sealed, "
                "halted = excluded.halted, updated_at = excluded.updated_at",
                (
                    s.endpoint,
                    s.trace_id,
                    s.harness,
                    s.native_key,
                    s.path,
                    s.root_id,
                    s.parent_id,
                    s.parent_step_seq,
                    s.generation,
                    s.stream_id,
                    s.next_seq,
                    json.dumps(s.position, sort_keys=True),
                    int(s.sealed),
                    s.halted,
                    _now(),
                ),
            )

    def streams(self, endpoint: str) -> list[StreamRow]:
        ids = [
            r[0]
            for r in self._db.execute(
                "SELECT trace_id FROM stream WHERE endpoint = ? ORDER BY updated_at",
                (endpoint,),
            )
        ]
        return [s for tid in ids if (s := self.stream(endpoint, tid)) is not None]

    # ---- the outbox ----------------------------------------------------------------------------
    def put_pending(self, endpoint: str, trace_id: str, op: PendingOp) -> None:
        with self._tx() as db:
            db.execute(
                "INSERT INTO pending (endpoint, trace_id, operation_id, generation, first_seq, next_seq, "
                "prev_position, next_position, seal, refs, envelope, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    endpoint,
                    trace_id,
                    op.operation_id,
                    op.generation,
                    op.first_seq,
                    op.next_seq,
                    json.dumps(op.prev_position, sort_keys=True),
                    json.dumps(op.next_position, sort_keys=True),
                    int(op.seal),
                    json.dumps(op.refs, sort_keys=True),
                    op.envelope,
                    _now(),
                ),
            )

    def pending(self, endpoint: str, trace_id: str) -> list[PendingOp]:
        rows = self._db.execute(
            "SELECT operation_id, generation, first_seq, next_seq, prev_position, next_position, seal, "
            "refs, envelope FROM pending WHERE endpoint = ? AND trace_id = ? ORDER BY first_seq, created_at",
            (endpoint, trace_id),
        ).fetchall()
        return [
            PendingOp(
                operation_id=r[0],
                generation=r[1],
                first_seq=r[2],
                next_seq=r[3],
                prev_position=json.loads(r[4]),
                next_position=json.loads(r[5]),
                seal=bool(r[6]),
                refs=json.loads(r[7]),
                envelope=bytes(r[8]),
            )
            for r in rows
        ]

    def commit(self, s: StreamRow, op: PendingOp) -> None:
        """The door's receipt for ``op`` arrived: advance the stream and retire the op atomically."""
        # A sealed session that grows again (a resumed transcript) re-opens with the new steps.
        s.sealed = op.seal or (s.sealed and op.next_seq == op.first_seq)
        s.next_seq = op.next_seq
        s.position = op.next_position
        with self._tx() as db:
            db.execute(
                "UPDATE stream SET next_seq = ?, position = ?, sealed = ?, updated_at = ? "
                "WHERE endpoint = ? AND trace_id = ?",
                (
                    s.next_seq,
                    json.dumps(s.position, sort_keys=True),
                    int(s.sealed),
                    _now(),
                    s.endpoint,
                    s.trace_id,
                ),
            )
            db.executemany(
                "INSERT OR REPLACE INTO step_ref (endpoint, trace_id, ref, seq) VALUES (?, ?, ?, ?)",
                [(s.endpoint, s.trace_id, ref, seq) for ref, seq in op.refs.items()],
            )
            db.execute(
                "DELETE FROM pending WHERE endpoint = ? AND trace_id = ? AND operation_id = ?",
                (s.endpoint, s.trace_id, op.operation_id),
            )

    def drop_pending(self, endpoint: str, trace_id: str) -> int:
        with self._tx() as db:
            return db.execute(
                "DELETE FROM pending WHERE endpoint = ? AND trace_id = ?",
                (endpoint, trace_id),
            ).rowcount

    # ---- refs and blobs ------------------------------------------------------------------------
    def ref_seq(self, endpoint: str, trace_id: str, ref: str) -> int | None:
        row = self._db.execute(
            "SELECT seq FROM step_ref WHERE endpoint = ? AND trace_id = ? AND ref = ?",
            (endpoint, trace_id, ref),
        ).fetchone()
        return int(row[0]) if row else None

    def find_ref(self, endpoint: str, ref: str) -> tuple[str, int] | None:
        """The (trace_id, seq) of the committed step named ``ref`` in any stream of this endpoint."""
        row = self._db.execute(
            "SELECT trace_id, seq FROM step_ref WHERE endpoint = ? AND ref = ? LIMIT 1",
            (endpoint, ref),
        ).fetchone()
        return (str(row[0]), int(row[1])) if row else None

    def blob(self, endpoint: str, root_id: str, sha256: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT ref FROM blob WHERE endpoint = ? AND root_id = ? AND sha256 = ?",
            (endpoint, root_id, sha256),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put_blob(
        self, endpoint: str, root_id: str, sha256: str, ref: dict[str, Any]
    ) -> None:
        with self._tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO blob (endpoint, root_id, sha256, ref) VALUES (?, ?, ?, ?)",
                (endpoint, root_id, sha256, json.dumps(ref, sort_keys=True)),
            )

    def forget_blobs(self, endpoint: str, root_id: str) -> None:
        with self._tx() as db:
            db.execute(
                "DELETE FROM blob WHERE endpoint = ? AND root_id = ?",
                (endpoint, root_id),
            )

    def counts(self, endpoint: str) -> dict[str, int]:
        streams, sealed, halted = self._db.execute(
            "SELECT count(*), coalesce(sum(sealed), 0), count(halted) FROM stream WHERE endpoint = ?",
            (endpoint,),
        ).fetchone()
        (pending,) = self._db.execute(
            "SELECT count(*) FROM pending WHERE endpoint = ?", (endpoint,)
        ).fetchone()
        return {
            "streams": streams,
            "sealed": sealed,
            "halted": halted,
            "pending": pending,
        }
