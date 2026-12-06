"""In-process stand-in for the AWOW v2 trace doors (``/sessions``, ``/blobs``, ``/ingest``).

A fake at the network edge, like ``FakeDatabricks``: real HTTP, real zstd, real JSON, and the invariants
the design doc states for the door (idempotent registration, contiguous ``next_seq``, ``operation_id``
receipt replay, blob-before-manifest, the 4 MiB envelope cap, bounded previews, stream-bound append
tokens). It proves the shipper honours that contract. It does not prove the mono ``traces-ingest`` pod
implements it: that pod does not exist yet, and until a test runs against it this is a coverage hole.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
from typing import Any
from urllib.parse import urlparse

import zstandard

ENROLLMENT_TOKEN = "awow-enroll-test"
ENVELOPE_CAP = 4 * 1024 * 1024
KINDS = {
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
PAYLOAD_CLASSES = {
    "structural",
    "identifier",
    "metadata",
    "prompt_payload",
    "tool_payload",
    "secret_bearing",
}


@dataclass
class Stream:
    stream_id: str
    generation: str
    next_seq: int = 0
    position: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    receipts: dict[str, tuple[bytes, dict]] = field(default_factory=dict)
    positions: dict[int, dict] = field(default_factory=lambda: {0: {}})
    sealed: bool = False


class AwowDoor:
    def __init__(self) -> None:
        self.base = ""
        self.port = 0
        self.reset()

    def reset(self) -> None:
        self.lock = threading.Lock()
        self.hmac_key = secrets.token_bytes(32)
        self.sessions: dict[str, dict] = {}
        self.streams: dict[tuple[str, str], Stream] = {}
        self.tokens: dict[str, tuple[str, str]] = {}
        self.blobs: dict[str, bytes] = {}  # blob_hmac hex -> content
        self.blob_by_sha: dict[tuple[str, str], dict] = {}
        self.uploads: dict[str, dict] = {}
        self.requests: list[tuple[str, str]] = []
        self.s3_auth_headers: list[str | None] = []
        self.presigned = False
        self.drop_receipts = (
            0  # commit, then answer 503 (the receipt is lost on the way back)
        )
        self.fail_ingests = 0  # answer 503 without committing
        self.expire_next_ingest = False  # answer 401 append_token_expired once
        self.ingest_calls = 0
        self.envelope_sizes: list[int] = []

    # ---- test helpers ----------------------------------------------------------------------------
    @property
    def endpoint(self) -> str:
        return f"{self.base}/api/v2/traces"

    def stream(self, trace_id: str) -> Stream:
        """The latest generation of a trace."""
        found = [s for (tid, _), s in self.streams.items() if tid == trace_id]
        assert found, f"no stream for {trace_id}"
        return found[-1]

    def content(self, step: dict) -> str | None:
        """What a reader hydrates for a step: the inline text, or the blob behind its ref."""
        if step.get("blob"):
            return self.blobs[step["blob"]["blob_hmac"]].decode("utf-8")
        return step.get("inline_text")

    def fail_over(self, trace_id: str, keep_seq: int) -> None:
        """An async standby took over without the tail after ``keep_seq`` (the design's failover case)."""
        s = self.stream(trace_id)
        s.steps = s.steps[:keep_seq]
        s.next_seq = keep_seq
        s.position = s.positions[keep_seq]
        s.receipts = {
            k: v for k, v in s.receipts.items() if v[1]["next_seq"] <= keep_seq
        }
        s.sealed = False

    def expire_tokens(self) -> None:
        self.tokens.clear()

    # ---- protocol ------------------------------------------------------------------------------
    def handle(
        self, method: str, path: str, headers, body: bytes
    ) -> tuple[int, dict | None]:
        self.requests.append((method, path))
        if path.startswith("/s3/"):
            self.s3_auth_headers.append(headers.get("Authorization"))
            return self._store_upload(path.removeprefix("/s3/"), body, answer_ref=False)
        prefix = "/api/v2/traces/"
        if not path.startswith(prefix):
            return 404, {"code": "not_found"}
        route = path.removeprefix(prefix)
        auth = (headers.get("Authorization") or "").removeprefix("Bearer ")
        if route == "sessions" and method == "POST":
            if auth != ENROLLMENT_TOKEN:
                return 401, {"code": "enrollment_required"}
            return self._register(json.loads(body))
        if auth not in self.tokens:
            return 401, {"code": "append_token_expired"}
        bound = self.tokens[auth]
        if route == "blobs" and method == "POST":
            return self._negotiate(bound, json.loads(body))
        if route.startswith("blobs/upload/") and method == "PUT":
            return self._store_upload(
                route.removeprefix("blobs/upload/"), body, answer_ref=True
            )
        if route == "ingest" and method == "POST":
            return self._ingest(bound, body)
        return 404, {"code": "not_found"}

    def _register(self, req: dict) -> tuple[int, dict]:
        trace_id, generation = req["trace_id"], req["generation"]
        session = self.sessions.setdefault(trace_id, {})
        for k, v in req.items():
            if v is not None and session.get(k) is None:
                session[k] = v
        if req.get("parent_id") and req["parent_id"] not in self.sessions:
            return 409, {
                "code": "parent_unknown",
                "error": f"parent {req['parent_id']} is not registered",
            }
        key = (trace_id, generation)
        if key not in self.streams:
            self.streams[key] = Stream(
                stream_id=secrets.token_hex(16), generation=generation
            )
        s = self.streams[key]
        token = secrets.token_hex(16)
        self.tokens[token] = key
        return 200, {
            "trace_id": trace_id,
            "stream_id": s.stream_id,
            "generation": generation,
            "next_seq": s.next_seq,
            "position": s.position,
            "append_token": token,
        }

    def _negotiate(self, bound: tuple[str, str], req: dict) -> tuple[int, dict]:
        session = self.sessions[bound[0]]
        if req["root_id"] != session["root_id"]:
            return 403, {"code": "root_mismatch"}
        known = self.blob_by_sha.get((req["root_id"], req["sha256"]))
        if known:
            return 200, {"ref": known}
        upload_id = secrets.token_hex(8)
        self.uploads[upload_id] = req
        # A presigned URL lives on another origin ("localhost" is not "127.0.0.1" to the client).
        url = (
            f"http://localhost:{self.port}/s3/{upload_id}"
            if self.presigned
            else f"blobs/upload/{upload_id}"
        )
        return 200, {"upload": {"method": "PUT", "url": url, "headers": {}}}

    def _store_upload(
        self, upload_id: str, body: bytes, *, answer_ref: bool
    ) -> tuple[int, dict | None]:
        req = self.uploads.pop(upload_id, None)
        if req is None:
            return 404, {"code": "no_such_upload"}
        if (
            hashlib.sha256(body).hexdigest() != req["sha256"]
            or len(body) != req["byte_length"]
        ):
            return 400, {"code": "digest_mismatch"}
        content = zstandard.ZstdDecompressor().decompress(body)
        if len(content) != req["uncompressed_bytes"]:
            return 400, {"code": "size_mismatch"}
        mac = hmac.new(self.hmac_key, content, "sha256").hexdigest()
        self.blobs[mac] = content
        ref = {
            "blob_backend": "s3_cas" if self.presigned else "pg_blob",
            "blob_hmac": mac,
            "blob_uri": f"s3://bucket/{mac}" if self.presigned else None,
            "byte_offset": None,
            "byte_length": len(body),
            "uncompressed_bytes": len(content),
        }
        self.blob_by_sha[(req["root_id"], req["sha256"])] = ref
        return 200, ({"ref": ref} if answer_ref else None)

    def _ingest(self, bound: tuple[str, str], body: bytes) -> tuple[int, dict]:
        self.ingest_calls += 1
        self.envelope_sizes.append(len(body))
        if self.expire_next_ingest:
            self.expire_next_ingest = False
            return 401, {"code": "append_token_expired"}
        if self.fail_ingests:
            self.fail_ingests -= 1
            return 503, {
                "code": "unavailable",
                "error": "standby promotion in progress",
            }
        if len(body) > ENVELOPE_CAP:
            return 413, {"code": "envelope_too_large"}
        env = json.loads(body)
        if (env["trace_id"], env["generation"]) != bound:
            return 403, {"code": "token_scope"}
        s = self.streams[bound]
        if env["stream_id"] != s.stream_id:
            return 403, {"code": "token_scope"}
        accepted = hmac.new(
            self.hmac_key, json.dumps(env["steps"], sort_keys=True).encode(), "sha256"
        ).digest()
        saved = s.receipts.get(env["operation_id"])
        if saved:
            if saved[0] != accepted:
                return 409, {"code": "operation_conflict"}
            return 200, {"receipt": saved[1]}
        if env["first_seq"] != s.next_seq:
            return 409, {"code": "seq_mismatch", "expected_next_seq": s.next_seq}
        steps = env["steps"]
        if [st["seq"] for st in steps] != list(
            range(env["first_seq"], env["next_seq"])
        ):
            return 422, {"code": "schema_rejected", "error": "non-contiguous seq"}
        for st in steps:
            if st["kind"] not in KINDS or st["payload_class"] not in PAYLOAD_CLASSES:
                return 422, {
                    "code": "schema_rejected",
                    "error": f"bad kind/class in {st['seq']}",
                }
            if st.get("synopsis") and len(st["synopsis"]) > 512:
                return 422, {
                    "code": "schema_rejected",
                    "error": "synopsis over 512 chars",
                }
            if st.get("inline_text") and len(st["inline_text"].encode()) > 2048:
                return 422, {
                    "code": "schema_rejected",
                    "error": "inline_text over 2 KiB",
                }
            if st.get("blob") and st["blob"]["blob_hmac"] not in self.blobs:
                return 409, {"code": "blobs_missing", "seq": st["seq"]}
        s.steps.extend(steps)
        s.next_seq = env["next_seq"]
        s.position = env["next_position"]
        s.positions[s.next_seq] = env["next_position"]
        s.sealed = env["seal"] or (s.sealed and not steps)
        receipt = {
            "operation_id": env["operation_id"],
            "first_seq": env["first_seq"],
            "next_seq": env["next_seq"],
            "next_position": env["next_position"],
            "accepted_hmac": accepted.hex(),
        }
        s.receipts[env["operation_id"]] = (accepted, receipt)
        if self.drop_receipts:
            self.drop_receipts -= 1
            return 503, {
                "code": "receipt_lost",
                "error": "committed, but the answer never arrived",
            }
        return 200, {"receipt": receipt}


def _handler_for(door: AwowDoor):
    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            with door.lock:
                status, payload = door.handle(
                    self.command, urlparse(self.path).path, self.headers, body
                )
            raw = json.dumps(payload).encode() if payload is not None else b""
            self.send_response(status)
            if payload is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = do_POST = do_PUT = _serve

        def log_message(self, format, *args) -> None:
            return

    return Handler


def start_door() -> tuple[AwowDoor, ThreadingHTTPServer]:
    door = AwowDoor()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(door))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    door.port = server.server_port
    door.base = f"http://127.0.0.1:{server.server_port}"
    return door, server


def steps_of(door: AwowDoor, trace_id: str) -> list[dict[str, Any]]:
    return door.stream(trace_id).steps
