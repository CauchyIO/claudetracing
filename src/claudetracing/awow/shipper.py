"""Ship harness sessions to the AWOW v2 doors: scrub, store payloads blob-first, send contiguous batches.

Order of operations per stream (design "Two clean ingest doors" and R01/R03/R13/R14):

1. Register (idempotent) and get the server's committed ``next_seq`` and ``position``.
2. Replay every journaled-but-unacknowledged batch under its original ``operation_id``.
3. When client and server still disagree, the server wins and the source is re-read from its position
   (a failover that lost an acknowledged tail is re-shipped from the local transcript).
4. Read new records from the cursor; scrub each payload; payloads over 2 KiB go to the BlobStore first;
   steps are cut into envelopes under the 4 MiB cap, journaled, sent, and committed on receipt.
5. Child sessions announced by the reader (subagents) ship after their parent, linked by
   ``parent_id`` and ``parent_step_seq``.
"""

from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from typing import Any
import uuid

import zstandard

from claudetracing.awow import provenance
from claudetracing.awow.journal import Journal, PendingOp, StreamRow
from claudetracing.awow.model import (
    PAYLOAD_CLASS,
    Draft,
    Reader,
    SessionRef,
    SourceRewritten,
    UnknownRecord,
)
from claudetracing.awow.scrub import flag_credentials
from claudetracing.awow.wire import (
    ENVELOPE_CAP_BYTES,
    DoorClient,
    DoorError,
    Registration,
)

_logger = logging.getLogger(__name__)

INLINE_TEXT_MAX_BYTES = (
    2048  # design: inline_text octet_length <= 2048; larger payloads go blob-first
)
SYNOPSIS_MAX_CHARS = 512  # design: synopsis char_length <= 512
ZSTD_LEVEL = 3  # design: "the shipper already compresses payloads with zstd -3"

# Fixed namespace: a session's trace_id is a pure function of (harness, native key), so every machine,
# hook and sweep that sees one session derives the same id without asking the server.
TRACE_NAMESPACE = uuid.UUID("0f4c7f3e-4f0b-5d8e-9a51-6c1f2a7d9b30")

PARENT_TRACE_ENV = "AWOW_PARENT_TRACE_ID"
PARENT_STEP_ENV = "AWOW_PARENT_STEP_SEQ"
ROOT_TRACE_ENV = "AWOW_ROOT_TRACE_ID"


def trace_id_for(harness: str, native_key: str) -> str:
    return str(uuid.uuid5(TRACE_NAMESPACE, f"{harness}:{native_key}"))


@dataclass
class StreamReport:
    harness: str
    native_key: str
    trace_id: str
    steps: int = 0
    batches: int = 0
    replayed: int = 0
    blobs_uploaded: int = 0
    blobs_reused: int = 0
    rotated: bool = False
    rewound: bool = False
    sealed: bool = False
    halted: str | None = None


@dataclass
class _Batch:
    first_seq: int
    prev_position: dict[str, Any]
    steps: list[str] = field(default_factory=list)  # serialized step JSON
    size: int = 0
    next_position: dict[str, Any] | None = None
    refs: dict[str, int] = field(default_factory=dict)

    @property
    def next_seq(self) -> int:
        return self.first_seq + len(self.steps)


class Shipper:
    def __init__(
        self,
        client: DoorClient,
        journal: Journal,
        readers: dict[str, Reader],
        *,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.client = client
        self.journal = journal
        self.readers = readers
        self.endpoint = client.endpoint
        self.environ = dict(os.environ if environ is None else environ)
        self._compressor = zstandard.ZstdCompressor(level=ZSTD_LEVEL)

    # ---- public --------------------------------------------------------------------------------
    def ship(
        self,
        session: SessionRef,
        *,
        seal: bool = False,
        verify: bool = False,
        seen: set[tuple[str, str]] | None = None,
    ) -> list[StreamReport]:
        """Ship one session and, after it, every child session its records announce.

        Without ``verify`` an unchanged file is skipped without a round trip (hooks re-check every
        subagent each turn). ``verify`` registers every stream, so a door that lost an acknowledged
        tail in a failover gets it re-shipped even for a session that has ended (sweeps do this).
        ``seen`` is shared across calls that ship several sessions of one tree (a parent, then the
        child a ``SubagentStop`` names), so no stream is shipped twice in one run.
        """
        reports: list[StreamReport] = []
        queue = [session]
        seen = set() if seen is None else seen
        while queue:
            current = queue.pop(0)
            key = (current.harness, current.native_key)
            if key in seen:
                continue
            seen.add(key)
            report, children = self._ship_stream(current, seal=seal, verify=verify)
            reports.append(report)
            queue.extend(children)
        return reports

    # ---- one stream ----------------------------------------------------------------------------
    def _parent(self, session: SessionRef) -> tuple[str | None, str | None, int | None]:
        """(parent_id, root_id, parent_step_seq) for a child session, or Nones for a root."""
        link = session.parent
        if link is not None:
            if link.ref:
                # Native call ids are unique, so the stream that committed the call is the parent,
                # even when it is itself a subagent of the session that named it.
                found = self.journal.find_ref(self.endpoint, link.ref)
                if found is not None:
                    parent_row = self.journal.stream(self.endpoint, found[0])
                    return (
                        found[0],
                        parent_row.root_id if parent_row else found[0],
                        found[1],
                    )
            parent_id = trace_id_for(link.harness, link.native_key)
            parent_row = self.journal.stream(self.endpoint, parent_id)
            return parent_id, parent_row.root_id if parent_row else parent_id, None
        if self.environ.get(PARENT_TRACE_ENV):
            # A managed launcher (Night cell, CI runner, a parent agent) names the spawning trace.
            parent_id = str(uuid.UUID(self.environ[PARENT_TRACE_ENV]))
            root_id = str(uuid.UUID(self.environ.get(ROOT_TRACE_ENV) or parent_id))
            step = self.environ.get(PARENT_STEP_ENV)
            return parent_id, root_id, int(step) if step else None
        return None, None, None

    def _row(self, session: SessionRef) -> StreamRow:
        trace_id = trace_id_for(session.harness, session.native_key)
        row = self.journal.stream(self.endpoint, trace_id)
        if row is not None:
            row.path = str(session.path)
            if (
                row.parent_id
                and row.parent_step_seq is None
                and session.parent
                and session.parent.ref
            ):
                parent_id, _, step = self._parent(session)
                if step is not None and parent_id == row.parent_id:
                    # The parent's call landed after the child registered; clearing stream_id
                    # skips the fast path so the next registration tells the door.
                    row.parent_step_seq = step
                    row.stream_id = None
                    self.journal.save_stream(row)
            return row
        parent_id, root_id, parent_step_seq = self._parent(session)
        row = StreamRow(
            endpoint=self.endpoint,
            trace_id=trace_id,
            harness=session.harness,
            native_key=session.native_key,
            path=str(session.path),
            root_id=root_id or trace_id,
            parent_id=parent_id,
            parent_step_seq=parent_step_seq,
            generation=str(uuid.uuid4()),
        )
        self.journal.save_stream(row)
        return row

    _SESSION_META_KEYS = frozenset(
        {
            "harness_version",
            "repo_url",
            "git_branch",
            "git_sha",
            "cwd",
            "cwd_name",
            "started_at",
            "run_id",
            "task_id",
            "wave",
            "attempt_id",
        }
    )

    def _register(
        self, row: StreamRow, session: SessionRef, meta: dict[str, Any]
    ) -> Registration:
        payload = {
            "trace_id": row.trace_id,
            "root_id": row.root_id,
            "parent_id": row.parent_id,
            "parent_step_seq": row.parent_step_seq,
            "harness": row.harness,
            "native_session_key": row.native_key,
            "generation": row.generation,
            "source": "transcript",
            "subagent_role": session.subagent_role,
            **{
                k: v
                for k, v in meta.items()
                if k in self._SESSION_META_KEYS and v is not None
            },
        }
        reg = self.client.register(payload)
        if reg.trace_id != row.trace_id or reg.generation != row.generation:
            raise DoorError(
                409,
                "registration_mismatch",
                {
                    "error": f"door answered {reg.trace_id}/{reg.generation}",
                    "expected": row.trace_id,
                },
            )
        row.stream_id = reg.stream_id
        self.journal.save_stream(row)
        return reg

    def _adopt(self, row: StreamRow, reg: Registration, report: StreamReport) -> None:
        """The server's committed cursor wins; the source is re-read from there."""
        if (reg.next_seq, reg.position) == (row.next_seq, row.position):
            return
        _logger.warning(
            "stream %s (%s %s): journal at seq %d, door at seq %d; re-reading the source from the door's position",
            row.trace_id,
            row.harness,
            row.native_key,
            row.next_seq,
            reg.next_seq,
        )
        report.rewound = True
        row.next_seq, row.position = reg.next_seq, reg.position
        row.sealed = False
        self.journal.save_stream(row)

    def _ship_stream(
        self, session: SessionRef, *, seal: bool, verify: bool
    ) -> tuple[StreamReport, list[SessionRef]]:
        trace_id = trace_id_for(session.harness, session.native_key)
        with self.journal.stream_lock(trace_id):
            row = self._row(session)
            report = StreamReport(session.harness, session.native_key, row.trace_id)
            if row.halted:
                report.halted = row.halted
                _logger.error("stream %s is halted: %s", row.trace_id, row.halted)
                return report, []
            children: list[SessionRef] = []
            if not verify and self._unchanged(row, session, seal):
                return report, self.readers[session.harness].children(session)
            while True:
                try:
                    self._run(row, session, report, children, seal=seal)
                    break
                except SourceRewritten as e:
                    _logger.warning(
                        "stream %s (%s): %s; starting generation 2+ from the top of the source",
                        row.trace_id,
                        session.path,
                        e,
                    )
                    self.journal.drop_pending(self.endpoint, row.trace_id)
                    row.generation = str(uuid.uuid4())
                    row.stream_id, row.next_seq, row.position, row.sealed = (
                        None,
                        0,
                        {},
                        False,
                    )
                    self.journal.save_stream(row)
                    report.rotated = True
            report.sealed = row.sealed
            report.halted = row.halted
            return report, children + self.readers[session.harness].children(session)

    def _unchanged(self, row: StreamRow, session: SessionRef, seal: bool) -> bool:
        """A byte-cursor stream whose file has not grown, with nothing pending and nothing to seal,
        needs no round trip (a hook re-checks every subagent of a session on each turn)."""
        offset = row.position.get("offset")
        if row.stream_id is None or offset is None or (seal and not row.sealed):
            return False
        if self.journal.pending(self.endpoint, row.trace_id):
            return False
        try:
            return session.path.stat().st_size == offset
        except FileNotFoundError:
            return True

    def _run(
        self,
        row: StreamRow,
        session: SessionRef,
        report: StreamReport,
        children: list[SessionRef],
        *,
        seal: bool,
    ) -> None:
        reader = self.readers[session.harness]
        meta = provenance.complete(reader.meta(session))
        reg = self._register(row, session, meta)
        token = reg.append_token
        if self.journal.pending(self.endpoint, row.trace_id):
            token = self._replay(row, session, meta, token, report)
            if row.halted:
                return
            reg = self._register(row, session, meta)
            token = reg.append_token
        self._adopt(row, reg, report)

        batch = _Batch(first_seq=row.next_seq, prev_position=row.position)
        try:
            for chunk in reader.read(session, row.position):
                children.extend(chunk.children)
                prepared = [
                    self._prepare(row, reg, d, token, report) for d in chunk.drafts
                ]
                serialized, refs = self._number(row, prepared, batch)
                added = sum(len(x.encode("utf-8")) + 1 for x in serialized)
                if (
                    batch.steps
                    and self._envelope_size(row, batch, chunk.position) + added
                    > ENVELOPE_CAP_BYTES
                ):
                    token = self._flush(
                        row, session, meta, batch, token, report, seal=False
                    )
                    batch = _Batch(first_seq=row.next_seq, prev_position=row.position)
                    serialized, refs = self._number(row, prepared, batch)
                    added = sum(len(x.encode("utf-8")) + 1 for x in serialized)
                batch.steps.extend(serialized)
                batch.size += added
                batch.refs.update(refs)
                batch.next_position = chunk.position
        except UnknownRecord as e:
            if batch.steps:
                self._flush(row, session, meta, batch, token, report, seal=False)
            row.halted = (
                f"unknown record after {json.dumps(row.position, sort_keys=True)}: {e}"
            )
            self.journal.save_stream(row)
            _logger.error("stream %s halted: %s", row.trace_id, row.halted)
            return
        if batch.steps or (seal and not row.sealed):
            self._flush(row, session, meta, batch, token, report, seal=seal)

    # ---- steps ---------------------------------------------------------------------------------
    def _prepare(
        self,
        row: StreamRow,
        reg: Registration,
        d: Draft,
        token: str,
        report: StreamReport,
    ) -> tuple[dict[str, Any], Draft]:
        """Scrub the payload and store it blob-first when it is over 2 KiB. Sequence numbers come later."""
        keep_meta = reg.content_mode == "retained" and reg.blob_backend != "byoc_s3"
        step: dict[str, Any] = {
            "seq": None,
            "parent_step_seq": None,
            "kind": d.kind,
            "provisional": False,
            "occurred_at": d.occurred_at,
            "model": d.model,
            "tool_name": d.tool_name,
            "tool_use_id": d.tool_use_id,
            "mcp_server": d.mcp_server,
            "skill_name": d.skill_name,
            "files_touched": sorted(set(d.files_touched)) if keep_meta else [],
            "exit_code": d.exit_code,
            "is_error": d.is_error,
            "duration_ms": d.duration_ms,
            "input_tokens": d.input_tokens,
            "output_tokens": d.output_tokens,
            "cache_read_tokens": d.cache_read_tokens,
            "cache_write_tokens": d.cache_write_tokens,
            "truncation_reason": d.truncation_reason,
            "payload_class": "structural",
            "synopsis": None,
            "inline_text": None,
            "blob": None,
            "attributes": d.attributes if keep_meta else {},
        }
        if d.text and reg.content_mode == "retained":
            flags = flag_credentials(d.text)
            step["payload_class"] = "secret_bearing" if flags else PAYLOAD_CLASS[d.kind]
            if flags and keep_meta:
                step["attributes"] = {
                    **step["attributes"],
                    "credential_flags": list(flags),
                }
            raw = d.text.encode("utf-8")
            if reg.blob_backend == "byoc_s3":
                step["blob"] = self._blob(row, reg, raw, token, report)
            else:
                step["synopsis"] = d.text[:SYNOPSIS_MAX_CHARS]
                if len(raw) <= INLINE_TEXT_MAX_BYTES:
                    step["inline_text"] = d.text
                else:
                    step["blob"] = self._blob(row, reg, raw, token, report)
        return step, d

    def _number(
        self,
        row: StreamRow,
        prepared: list[tuple[dict[str, Any], Draft]],
        batch: _Batch,
    ) -> tuple[list[str], dict[str, int]]:
        out: list[str] = []
        refs: dict[str, int] = {}
        seq = batch.next_seq
        for step, d in prepared:
            parent_step_seq = None
            if d.parent_ref:
                parent_step_seq = refs.get(d.parent_ref, batch.refs.get(d.parent_ref))
                if parent_step_seq is None:
                    parent_step_seq = self.journal.ref_seq(
                        self.endpoint, row.trace_id, d.parent_ref
                    )
            for ref in d.refs:
                refs[ref] = seq
            out.append(
                json.dumps(
                    {**step, "seq": seq, "parent_step_seq": parent_step_seq},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            seq += 1
        return out, refs

    def _blob(
        self,
        row: StreamRow,
        reg: Registration,
        raw: bytes,
        token: str,
        report: StreamReport,
    ) -> dict[str, Any]:
        content_sha = hashlib.sha256(raw).hexdigest()
        cached = self.journal.blob(self.endpoint, row.root_id, content_sha)
        if cached is not None:
            report.blobs_reused += 1
            return cached
        data = self._compressor.compress(raw)
        ref = self.client.put_blob(
            token,
            root_id=row.root_id,
            trace_id=row.trace_id,
            data=data,
            sha256=hashlib.sha256(data).hexdigest(),
            uncompressed_bytes=len(raw),
            raw=raw,
            reg=reg,
        )
        self.journal.put_blob(self.endpoint, row.root_id, content_sha, ref)
        report.blobs_uploaded += 1
        return ref

    # ---- batches -------------------------------------------------------------------------------
    def _head(
        self, row: StreamRow, batch: _Batch, next_position: dict, op_id: str, seal: bool
    ) -> dict:
        return {
            "trace_id": row.trace_id,
            "stream_id": row.stream_id,
            "generation": row.generation,
            "operation_id": op_id,
            "first_seq": batch.first_seq,
            "next_seq": batch.next_seq,
            "prev_position": batch.prev_position,
            "next_position": next_position,
            "seal": seal,
        }

    def _envelope(self, head: dict, steps: list[str]) -> bytes:
        text = json.dumps(
            {**head, "steps": []}, ensure_ascii=False, separators=(",", ":")
        )
        # text ends with '"steps":[]}': splice the pre-serialized steps between the brackets.
        return (text[:-2] + ",".join(steps) + "]}").encode("utf-8")

    def _envelope_size(self, row: StreamRow, batch: _Batch, next_position: dict) -> int:
        head = self._head(row, batch, next_position, str(uuid.UUID(int=0)), True)
        return len(self._envelope(head, [])) + batch.size

    def _flush(
        self,
        row: StreamRow,
        session: SessionRef,
        meta: dict[str, Any],
        batch: _Batch,
        token: str,
        report: StreamReport,
        *,
        seal: bool,
    ) -> str:
        next_position = (
            batch.next_position if batch.next_position is not None else row.position
        )
        op_id = str(uuid.uuid4())
        envelope = self._envelope(
            self._head(row, batch, next_position, op_id, seal), batch.steps
        )
        op = PendingOp(
            operation_id=op_id,
            generation=row.generation,
            first_seq=batch.first_seq,
            next_seq=batch.next_seq,
            prev_position=batch.prev_position,
            next_position=next_position,
            seal=seal,
            refs=batch.refs,
            envelope=envelope,
        )
        self.journal.put_pending(
            self.endpoint, row.trace_id, op
        )  # durable before the network
        token = self._send(row, session, meta, op, token)
        self.journal.commit(row, op)
        report.steps += len(batch.steps)
        report.batches += 1
        return token

    def _send(
        self,
        row: StreamRow,
        session: SessionRef,
        meta: dict[str, Any],
        op: PendingOp,
        token: str,
    ) -> str:
        try:
            self.client.ingest(token, op.envelope)
        except DoorError as e:
            if e.code not in ("append_token_expired", "append_token_refused"):
                raise
            token = self._register(row, session, meta).append_token
            self.client.ingest(token, op.envelope)
        return token

    def _replay(
        self,
        row: StreamRow,
        session: SessionRef,
        meta: dict[str, Any],
        token: str,
        report: StreamReport,
    ) -> str:
        for op in self.journal.pending(self.endpoint, row.trace_id):
            if op.generation != row.generation:
                self.journal.drop_pending(self.endpoint, row.trace_id)
                return token
            try:
                token = self._send(row, session, meta, op, token)
            except DoorError as e:
                if e.code in (
                    "seq_mismatch",
                    "seq_gap",
                    "blobs_missing",
                    "blob_missing",
                ):
                    _logger.warning(
                        "stream %s: journaled batch %s refused on replay (%s); rebuilding from the source",
                        row.trace_id,
                        op.operation_id,
                        e,
                    )
                    self.journal.drop_pending(self.endpoint, row.trace_id)
                    if e.code in ("blobs_missing", "blob_missing"):
                        self.journal.forget_blobs(self.endpoint, row.root_id)
                    return token
                if e.code in ("operation_conflict", "operation_reused"):
                    row.halted = f"operation {op.operation_id} conflicts with the door's copy: {e}"
                    self.journal.save_stream(row)
                    _logger.error("stream %s halted: %s", row.trace_id, row.halted)
                    return token
                raise
            self.journal.commit(row, op)
            report.replayed += 1
            report.steps += op.next_seq - op.first_seq
        return token
