# ADR-001: AWOW v2 endpoint: wire contract and shipper decisions

## Status

Accepted (client side). The server side, the mono `traces-ingest` pod, is being built separately. This record is the contract it must answer.

## Context

The agent-trace engine design (awow mono `proposals/2026-12-05-agent-trace-engine-pg19-design.md`) makes claudetracing the capture side for eight harnesses. It sends steps to two doors: transcript batches and the content-addressed BlobStore. The design fixes the invariants: blob before manifest, contiguous `next_seq`, `operation_id` replay, scrubbing before any digest, the 4 MiB envelope and the 2 KiB inline limit. It does not fix the request shapes. This ADR does.

## Contract

All calls are JSON over TLS under `<endpoint>`, for example `https://traces.mesh:8444/api/v2/traces`. Errors are `{"code": ..., "error": ...}`.

| Call | Auth | Body | Answer |
|---|---|---|---|
| `POST /sessions` | enrollment token | `trace_id`, `root_id`, `parent_id`, `parent_step_seq`, `harness`, `native_session_key`, `generation`, `source`, `subagent_role`, provenance (`harness_version`, `git_branch`, `git_sha`, `repo_url`, `cwd`, `started_at`) | `trace_id`, `stream_id`, `generation`, `next_seq`, `position`, `append_token` |
| `POST /blobs` | append token | `root_id`, `trace_id`, `sha256` (of the zstd bytes), `byte_length`, `uncompressed_bytes`, `compression` | `{"ref"}` if stored, else `{"upload": {method, url, headers}}` |
| `PUT <upload.url>` | append token if same origin, none otherwise | zstd bytes | the door's own URL answers `{"ref"}`. A presigned object store answers nothing; the client then repeats `POST /blobs` to get the `ref` |
| `POST /ingest` | append token | `trace_id`, `stream_id`, `generation`, `operation_id`, `first_seq`, `next_seq`, `prev_position`, `next_position`, `seal`, `steps[]` | `{"receipt": {operation_id, first_seq, next_seq, next_position, accepted_hmac}}` |

- **Registration** is idempotent on `(trace_id, generation)`. Fields fill in when null and are never overwritten, so a later call can add a `parent_step_seq` that was unknown at first. `trace_id` is `uuid5(fixed namespace, "<harness>:<native key>")`, so every machine derives the same id. The parent must be registered first; otherwise answer `409 parent_unknown`.
- **Ingest** requires `first_seq == stream.next_seq` (`409 seq_mismatch`). A repeated `operation_id` answers the saved receipt, or `409 operation_conflict` if the steps differ. A step whose `blob` is not stored answers `409 blobs_missing`. An expired token answers `401 append_token_expired`. `seal` sets the session's end; a later contiguous batch re-opens it.
- **Steps** carry the `trace.step` columns plus `cache_read_tokens` and `cache_write_tokens`, which the session rollups need. A payload is one of `inline_text` (at most 2048 bytes) or `blob` (a ref). `synopsis` holds the first 512 characters of the scrubbed payload.
- **Positions** are opaque to the server, which stores and returns them. For JSONL sources they are `{offset, anchor_sha, anchor_len, carry}`; for snapshot sources (OpenCode, Gemini CLI), `{messages, last_id}`.

## Options considered and decisions

### Scrubbing granularity

`uc_traces`' `scrub_credentials` fails closed per value: a multi-line value with any credential keyword is replaced whole, and `name =` counts as a keyword. Applied to a whole tool log, diff or file read, it erases almost every payload. The shipper keeps uc_traces' patterns and markers byte for byte and applies them per line, after removing PEM private-key blocks whole. JSON-escaped values stay on one line and keep the whole-value rule. **The gap we accept**: a multi-line secret in raw text whose continuation lines carry no keyword.

### Who computes `blob_hmac`

The design keys blob digests with a tenant HMAC key held outside the database. The client sends only a transfer SHA-256, and the server computes the HMAC, so the key never reaches a laptop. The client deduplicates locally by the SHA-256 of the scrubbed content within each root tree.

### Sealing with the root DEK

This is not done client-side. The design says payloads are sealed under the root session's DEK, but it defines no way to deliver that key to a shipper. In Stage 1 (`pg_blob`) the server can seal on write. Stage 2 `byoc_s3`, where the client uploads straight to a customer bucket, needs that key-delivery contract first.

### Client vs server on disagreement

When the two disagree, the server's committed `(next_seq, position)` wins. The client re-reads its local source from that position. This one rule covers a lost receipt, a lost local journal, and a failover that lost an acknowledged tail. Hooks skip unchanged files without a round trip. `traces ship` registers every stream, so ended sessions are verified too.

### Unknown records

Every record ships: records the reader does not model become `system` steps carrying the record. Only a record that is not JSON halts the stream, and the halt is visible in `traces status`. Halting on every new record type would stop capture after each harness update.

### Rewritten sources

If the bytes under the cursor change, or a snapshot's k-th message id changes, the client opens a new `generation` and re-ships from the top. The old generation stays on the server.

## Consequences

- The mono `traces-ingest` pod must implement the table above. `tests/awow_door.py` is the reference fake and lists each invariant. Until a test runs against the real pod, the shipper's server side is a coverage hole.
- OpenCode, Pi and Gemini CLI depend on sweeps (`traces ship`, by hand or on a schedule). A hook for each is follow-up work.
- The Copilot CLI and Gemini CLI readers follow the existing Copilot converter and Harbor's converter; no local session existed to capture.
