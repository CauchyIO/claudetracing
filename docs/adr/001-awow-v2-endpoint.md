# ADR-001: AWOW v2 endpoint: wire contract and shipper decisions

## Status

Accepted and verified end-to-end against `awow/platform/console/trace_ingest.py` (`TraceIngestApp` + PostgreSQL 19 + S3/BYOC CAS).

## Context

The agent-trace engine design (awow mono `proposals/2026-12-05-agent-trace-engine-pg19-design.md`) makes claudetracing the capture side for eight harnesses. It sends steps to two doors: transcript batches and the content-addressed BlobStore. The design fixes the invariants: blob before manifest, contiguous `next_seq`, `operation_id` replay, scrubbing before any digest, the 4 MiB envelope and the 2 KiB inline limit. It does not fix the request shapes. This ADR does.

## Contract

All calls are JSON over TLS under `<endpoint>`, for example `https://traces.mesh:8444/api/v2/traces`. Errors are `{"code": ..., "error": ...}` (or `{"code": ..., "detail": ...}`).

| Call | Auth | Body | Answer |
|---|---|---|---|
| `POST /sessions` | enrollment token | `trace_id`, `root_id`, `parent_id`, `parent_step_seq`, `harness`, `native_session_key`, `generation`, `source`, `subagent_role`, provenance (`harness_version`, `git_branch`, `git_sha`, `repo_url`, `cwd`, `started_at`) | `trace_id`, `root_id`, `bucket`, `stream_id`, `generation`, `next_seq`, `position`, `append_token`, plus pod policy (`blob_backend`, `content_free_rung_enforced`, `seal` grant when `s3_cas`/`byoc_s3`) |
| `PUT /blobs` | append token | scrubbed UTF-8 bytes (`pg_blob` backend on `traces-ingest`) | `{"ref": {backend, hmac, byte_length, uncompressed_bytes, compression}}` |
| `POST /blobs/presign` | append token | `hmac` (hex), `byte_length` (sealed `AWTB1` bytes), `uncompressed_bytes` (`s3_cas` / `byoc_s3`) | `{"backend", "url", "headers", "expires_in", "ref"}` -> client `PUT <url>` with sealed `AWTB1` envelope |
| `POST /blobs` | append token | fallback contract-fake handshake (`root_id`, `trace_id`, `sha256`, `byte_length`, `uncompressed_bytes`, `compression`) | `{"ref"}` if stored, else `{"upload": {method, url, headers}}` |
| `POST /ingest` | append token | `trace_id`, `stream_id`, `generation`, `operation_id`, `first_seq`, `next_seq`, `prev_position`, `next_position`, `seal`, `steps[]` | `{"receipt": {operation_id, first_seq, next_seq, next_position, accepted_hmac}}` |

- **Registration** is idempotent on `(trace_id, generation)`. Fields fill in when null and are never overwritten, so a later call can add a `parent_step_seq` that was unknown at first. `trace_id` is `uuid5(fixed namespace, "<harness>:<native key>")`, so every machine derives the same id. The parent must be registered first; otherwise answer `409` (`parent_missing` / `parent_unknown`).
- **Ingest** requires `first_seq == stream.next_seq` (`409 seq_gap` / `seq_mismatch`). A repeated `operation_id` answers the saved receipt, or `409 operation_reused` / `operation_conflict` if the steps differ. A step whose `blob` is not stored answers `409 blob_missing` / `blobs_missing`. An expired or wrong-session token answers `401` (`append_token_refused` / `append_token_expired`). `seal` marks the session's turn boundary (`ended_at` / `completeness`); a later contiguous batch on an interactive session re-opens the stream.
- **Steps** carry the `trace.step` columns plus `cache_read_tokens` and `cache_write_tokens`, which the session rollups need. A payload is one of `inline_text` (at most 2048 bytes) or `blob` (a ref). `synopsis` holds the first 512 characters of the scrubbed payload unless `byoc_s3` or `content_free_rung_enforced` is active, in which case all non-empty payloads spill to `byoc_s3` / `BlobStore` and PostgreSQL stores neither `synopsis`, `inline_text` nor `metadata`.
- **Positions** are opaque to the server, which stores and returns them. For JSONL sources they are `{offset, anchor_sha, anchor_len, carry}`; for snapshot sources (OpenCode, Gemini CLI), `{messages, last_id}`.

## Options considered and decisions

### Scrubbing granularity

`uc_traces`' `scrub_credentials` fails closed per value: a multi-line value with any credential keyword is replaced whole, and `name =` counts as a keyword. Applied to a whole tool log, diff or file read, it erases almost every payload. The shipper keeps uc_traces' patterns and markers byte for byte and applies them per line, after removing PEM private-key blocks whole. JSON-escaped values stay on one line and keep the whole-value rule. **The gap we accept**: a multi-line secret in raw text whose continuation lines carry no keyword.

### Who computes `blob_hmac` and seals with the root DEK

- In Stage 1 (`pg_blob`), the shipper sends scrubbed UTF-8 bytes to `PUT /blobs` over TLS; the `traces-ingest` pod computes the keyed `blob_hmac`, compresses (`zlib`), and seals (`AWTB1`, AES-256-GCM bound to `(tenant_id, bucket, root_id, blob_hmac)`) on write so key material stays inside the pod.
- In Stage 2 (`s3_cas` and `byoc_s3`), `POST /sessions` returns a session-scoped `seal` grant (`tenant_id`, root `dek`, and root-scoped `address_key`, never the pod master KEK or tenant HMAC root key). The shipper computes `HMAC-SHA256(address_key, scrubbed_utf8)`, seals the `zlib`-compressed payload in an `AWTB1` AES-256-GCM envelope with AAD `awow-trace-blob-v1\0 || tenant_id || bucket || root_id || hmac`, requests a presigned URL from `POST /blobs/presign`, and `PUT`s ciphertext straight to the S3 / customer BYOC bucket before committing `POST /ingest`.

### Client vs server on disagreement

When the two disagree, the server's committed `(next_seq, position)` wins. The client re-reads its local source from that position. This one rule covers a lost receipt, a lost local journal, and a failover that lost an acknowledged tail. Hooks skip unchanged files without a round trip. `traces ship` registers every stream, so ended sessions are verified too.

### Unknown records

Every record ships: records the reader does not model become `system` steps carrying the record. Only a record that is not JSON halts the stream, and the halt is visible in `traces status`. Halting on every new record type would stop capture after each harness update.

### Rewritten sources

If the bytes under the cursor change, or a snapshot's k-th message id changes, the client opens a new `generation` and re-ships from the top. The old generation stays on the server.

## Consequences

- `TraceIngestApp` in `awow/platform/console/trace_ingest.py` implements the server side; `tests/awow_door.py` remains the fast offline reference fake for unit tests, and `tests/console/test_trace_engine_pg19.py` verifies the live `Shipper` + `DoorClient` -> `TraceIngestApp` + PostgreSQL 19 + `byoc_s3` flow end to end.
- OpenCode, Pi and Gemini CLI depend on sweeps (`traces ship`, by hand or on a schedule). A hook for each is follow-up work.
- The Copilot CLI and Gemini CLI readers follow the existing Copilot converter and Harbor's converter; no local session existed to capture.
