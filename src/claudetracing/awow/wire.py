"""HTTP client for the AWOW v2 trace doors (design: proposals/2026-12-05-agent-trace-engine-pg19-design.md).

Three calls, JSON over TLS, all under ``<endpoint>`` (e.g. ``https://traces.mesh:8444/api/v2/traces``):

``POST <endpoint>/sessions``  (enrollment bearer token)
    Idempotent on ``trace_id`` + ``generation``. Body: ``trace_id``, ``root_id``, ``parent_id``,
    ``parent_step_seq``, ``harness``, ``native_session_key``, ``generation``, ``source`` and provenance
    (``cwd_name``, ``git_branch``, ``harness_version``, ``subagent_role`` ...). Answer: ``stream_id``,
    ``next_seq``, ``position`` (the server's committed cursor) and a short-lived ``append_token`` bound to
    ``(trace_id, stream_id, generation)`` (R07). The client reconciles its journal against ``next_seq``.

``POST <endpoint>/blobs``  (append token), then ``PUT`` the returned upload URL
    Negotiates one payload: ``root_id``, ``trace_id``, ``sha256`` (of the zstd bytes, for transfer
    integrity), ``byte_length``, ``uncompressed_bytes``, ``compression``. Answer: ``{"ref": ...}`` when the
    blob is already stored, else ``{"upload": {"method", "url", "headers"}}``. A relative URL is the door
    itself (Stage 1 ``pg_blob``) and answers ``{"ref": ...}``; an absolute URL on another origin is a
    presigned object PUT (Stage 2 ``s3_cas`` / ``byoc_s3``), never receives the bearer token, and is
    followed by the same ``POST <endpoint>/blobs`` to collect the ``ref``. A ``ref`` is ``blob_backend``,
    ``blob_hmac``, ``blob_uri``, ``byte_offset``, ``byte_length``, ``uncompressed_bytes``. The
    tenant-keyed ``blob_hmac`` (over the scrubbed content) is the server's: the HMAC key never leaves it.

``POST <endpoint>/ingest``  (append token)
    One contiguous batch: ``trace_id``, ``stream_id``, ``generation``, ``operation_id``, ``first_seq``,
    ``next_seq``, ``prev_position``, ``next_position``, ``seal`` and ``steps``. The JSON envelope is capped
    at 4 MiB. A retry with the same ``operation_id`` answers the saved receipt (R14); ``first_seq`` must
    equal the stream's ``next_seq`` (R03). Errors carry a ``code``: ``seq_mismatch`` and
    ``operation_conflict`` (409), ``blobs_missing`` (409, a referenced blob is not stored),
    ``schema_rejected`` (422), ``append_token_expired`` (401).
"""

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import logging
import os
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
import zlib

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_logger = logging.getLogger(__name__)

ENVELOPE_CAP_BYTES = (
    4 * 1024 * 1024
)  # the ingest door's envelope cap (design: "4 MiB envelope cap")
HTTP_TIMEOUT_ENV = "AWOW_TRACES_HTTP_TIMEOUT"


class DoorError(RuntimeError):
    """The door refused a call. ``code`` is the door's machine-readable reason."""

    def __init__(self, status: int, code: str, detail: dict[str, Any]) -> None:
        super().__init__(f"HTTP {status} {code}: {detail.get('error') or detail}")
        self.status = status
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Registration:
    trace_id: str
    stream_id: str
    generation: str
    next_seq: int
    position: dict[str, Any]
    append_token: str
    root_id: str | None = None
    bucket: str | None = None
    blob_backend: str | None = None
    content_mode: str = "retained"
    seal: dict[str, Any] | None = None


def _seal_awtb1(raw: bytes, reg: Registration) -> tuple[str, bytes]:
    """Seal scrubbed UTF-8 bytes under the server-issued root SealGrant (AWTB1 zlib + AES-256-GCM)."""
    assert reg.seal is not None and reg.root_id is not None and reg.bucket is not None
    addr_key = base64.b64decode(reg.seal["address_key"])
    dek = base64.b64decode(reg.seal["dek"])
    address = hmac.new(addr_key, raw, hashlib.sha256).digest()
    aad = (
        f"awow:trace:blob:{reg.seal['tenant_id']}:{reg.bucket}:{reg.root_id}:{address.hex()}"
    ).encode("utf-8")
    header = b"AWTB1\x01"
    nonce = os.urandom(12)
    ciphertext = AESGCM(dek).encrypt(nonce, zlib.compress(raw), aad + header)
    return address.hex(), header + nonce + ciphertext


def _timeout() -> float | None:
    """Seconds per HTTP call, from ``AWOW_TRACES_HTTP_TIMEOUT``; unset means the OS TCP timeouts apply.

    No default is invented here: a run cut short loses nothing (the journal replays it), so the only
    question is how long one stuck call may hold a stream, which is the operator's call.
    """
    raw = os.environ.get(HTTP_TIMEOUT_ENV, "").strip()
    return float(raw) if raw else None


class DoorClient:
    """One endpoint. Holds the enrollment token; append tokens are passed per call."""

    def __init__(self, endpoint: str, token: str) -> None:
        self.endpoint = endpoint.rstrip("/")
        self._token = token
        self._origin = urlparse(self.endpoint)[:2]

    def _call(
        self,
        method: str,
        url: str,
        *,
        token: str | None,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        sent = dict(headers or {})
        if token is not None:
            if urlparse(url)[:2] != self._origin:
                raise ValueError(
                    f"refusing to send the AWOW bearer token to {urlparse(url).netloc}"
                )
            sent["Authorization"] = f"Bearer {token}"
        request = Request(url, data=body, method=method, headers=sent)
        try:
            with urlopen(request, timeout=_timeout()) as response:
                raw = response.read()
                is_json = "json" in (response.headers.get("Content-Type") or "")
        except HTTPError as e:
            raw = e.read()
            try:
                detail = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                detail = {"error": raw[:2048].decode("utf-8", "replace")}
            if not isinstance(detail, dict):
                detail = {"error": detail}
            raise DoorError(
                e.code, str(detail.get("code") or "http_error"), detail
            ) from e
        # An object store answers a presigned PUT with an empty or XML body: nothing to parse.
        return json.loads(raw) if raw and is_json else {}

    def _post_json(self, path: str, payload: dict, *, token: str) -> dict[str, Any]:
        return self._call(
            "POST",
            f"{self.endpoint}/{path}",
            token=token,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    def register(self, payload: dict[str, Any]) -> Registration:
        answer = self._post_json("sessions", payload, token=self._token)
        return Registration(
            trace_id=str(answer["trace_id"]),
            stream_id=str(answer["stream_id"]),
            generation=str(answer["generation"]),
            next_seq=int(answer["next_seq"]),
            position=dict(answer.get("position") or {}),
            append_token=str(answer["append_token"]),
            root_id=str(answer["root_id"]) if answer.get("root_id") else None,
            bucket=str(answer["bucket"]) if answer.get("bucket") else None,
            blob_backend=(
                str(answer["blob_backend"]) if answer.get("blob_backend") else None
            ),
            content_mode=str(answer.get("content_mode") or "retained"),
            seal=dict(answer["seal"]) if isinstance(answer.get("seal"), dict) else None,
        )

    def put_blob(
        self,
        append_token: str,
        *,
        root_id: str,
        trace_id: str,
        data: bytes,
        sha256: str,
        uncompressed_bytes: int,
        raw: bytes | None = None,
        reg: Registration | None = None,
    ) -> dict[str, Any]:
        """Store one payload (blob first, before any step references it). Returns its ``ref``."""
        if reg is not None and reg.blob_backend is not None:
            plain = raw if raw is not None else data
            if reg.seal is not None:
                addr_hex, envelope = _seal_awtb1(plain, reg)
                presigned = self._post_json(
                    "blobs/presign",
                    {
                        "hmac": addr_hex,
                        "byte_length": len(envelope),
                        "uncompressed_bytes": len(plain),
                    },
                    token=append_token,
                )
                self._call(
                    str(presigned.get("method") or "PUT"),
                    str(presigned["url"]),
                    token=None,
                    body=envelope,
                )
                return dict(presigned["ref"])
            return self._call(
                "PUT",
                f"{self.endpoint}/blobs",
                token=append_token,
                body=plain,
                headers={"Content-Type": "text/plain; charset=utf-8"},
            )
        negotiate = {
            "root_id": root_id,
            "trace_id": trace_id,
            "sha256": sha256,
            "byte_length": len(data),
            "uncompressed_bytes": uncompressed_bytes,
            "compression": "zstd",
        }
        answer = self._post_json("blobs", negotiate, token=append_token)
        if answer.get("ref"):
            return dict(answer["ref"])
        upload = answer["upload"]
        url = urljoin(self.endpoint + "/", str(upload["url"]))
        same_origin = urlparse(url)[:2] == self._origin
        stored = self._call(
            str(upload.get("method") or "PUT"),
            url,
            token=append_token if same_origin else None,
            body=data,
            headers={
                "Content-Type": "application/zstd",
                **{str(k): str(v) for k, v in (upload.get("headers") or {}).items()},
            },
        )
        if stored.get("ref"):
            return dict(stored["ref"])
        answer = self._post_json("blobs", negotiate, token=append_token)
        if not answer.get("ref"):
            raise DoorError(
                502,
                "blob_not_stored",
                {"error": "upload finished but the door has no ref", **answer},
            )
        return dict(answer["ref"])

    def ingest(self, append_token: str, envelope: bytes) -> dict[str, Any]:
        """Send one serialized batch envelope; returns the receipt."""
        if len(envelope) > ENVELOPE_CAP_BYTES:
            raise ValueError(
                f"batch envelope is {len(envelope)} bytes, over the door's {ENVELOPE_CAP_BYTES}-byte cap"
            )
        answer = self._call(
            "POST",
            f"{self.endpoint}/ingest",
            token=append_token,
            body=envelope,
            headers={"Content-Type": "application/json"},
        )
        return dict(answer.get("receipt") or answer)
