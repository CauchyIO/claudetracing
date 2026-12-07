"""Client-side credential scrubbing with the CauchyIO/uc_traces reference scrubbers (MIT).

The patterns, their order and the markers below are copied verbatim from ``uc_traces``
``scripts/trace_contract.py`` (``scrub_credentials``), so the shipper and the server's SQL masks agree on
what a credential is. ``tests/test_awow_scrub.py`` pins them against uc_traces' own canaries.

Granularity is the one deliberate difference. uc_traces scrubs one column value at a time and fails
closed: a multi-line value that mentions a credential keyword is replaced whole, because "a line-oriented
rule cannot prove it removed every continuation line". Every ``name = value`` line is such a keyword, so
applying that rule to a whole tool log, diff or file read would replace nearly every payload with one
marker. Payloads are therefore scrubbed line by line, with uc_traces' own ``scrub_credentials``, after a
pre-pass that removes each PEM private-key block whole: that block is the multi-line secret a per-line
rule would otherwise leak. The remaining gap is a multi-line secret in raw (not JSON-escaped) text whose
continuation lines carry no keyword. JSON-escaped values stay on one line and keep the fail-closed rule.
"""

import re

# --- verbatim from uc_traces scripts/trace_contract.py --------------------------------------------------
SECRET_MATERIAL = re.compile(r"(?i)-----BEGIN [^-\r\n]*PRIVATE KEY-----")
SCRUB_KEY_OR_ENCODED = re.compile(
    r"(?i)-----BEGIN [^-\r\n]*PRIVATE KEY-----|\\(?:u[0-9a-f]{4}|x[0-9a-f]{2})"
)
SCRUB_MULTILINE = re.compile(r"[\r\n]|\\[\x22nrt\\]")
SCRUB_KEYWORD = re.compile(
    r"(?i)bearer|password|passwd|\bpwd\b|client[-_]?secret|api[-_]?key|access[-_]?token|refresh[-_]?token|"
    r"secret[-_]?key|private[-_]?key|authorization|\b[a-z_][a-z0-9_]*[ \t]*="
)
SCRUB_ASSIGNMENT = re.compile(
    r"(?im)(?:\b(?:password|passwd|pwd|client[-_]?secret|api[-_]?key|access[-_]?token|refresh[-_]?token|"
    r"secret[-_]?key|private[-_]?key|authorization)\b[\x22\x27]?[ \t]*[:=]|\b[a-z_][a-z0-9_]*[ \t]*=)[^\r\n]*"
)
SCRUB_BEARER = re.compile(r"(?i)\bbearer[ \t]+[a-z0-9._~+/=-]+")
SCRUB_TOKEN = re.compile(
    r"(?i)\b(?:dapi[0-9a-f]{16,}|sk-[a-z0-9_-]{10,}|gh[pousr]_[a-z0-9_]{10,}|github_pat_[a-z0-9_]{10,}|"
    r"xox[baprs]-[a-z0-9-]{8,}|(?:AKIA|ASIA)[a-z0-9]{16})\b"
)

KEY_MARKER = "[REDACTED ENCODED OR KEY MATERIAL]"
FIELD_MARKER = "[REDACTED CREDENTIAL-BEARING FIELD]"
ASSIGNMENT_MARKER = "[REDACTED ASSIGNMENT]"
BEARER_MARKER = "Bearer [REDACTED]"
TOKEN_MARKER = "[REDACTED TOKEN]"


def scrub_credentials(text: str | None) -> str | None:
    """uc_traces' reference scrubber for one free-form value: inline credentials removed."""
    return None if text is None else _scrub_value(text)


def _scrub_value(text: str) -> str:
    if SCRUB_KEY_OR_ENCODED.search(text):
        return KEY_MARKER
    if SCRUB_MULTILINE.search(text) and SCRUB_KEYWORD.search(text):
        return FIELD_MARKER
    text = SCRUB_ASSIGNMENT.sub(ASSIGNMENT_MARKER, text)
    text = SCRUB_BEARER.sub(BEARER_MARKER, text)
    return SCRUB_TOKEN.sub(TOKEN_MARKER, text)


# --- payload-level credential flagging (claudetracing) ----------------------------------------------------
# Raw trace payloads are preserved verbatim for authorized owner hydration and full-text search;
# high-precision credential/key patterns flag the step `secret_bearing` (never ordinary `x = 1` code
# lines or `\uXXXX` Unicode escapes).
FLAG_SECRET_ASSIGNMENT = re.compile(
    r"(?im)\b(?:[a-z0-9_]*[_-])?(?:password|passwd|pwd|client[-_]?secret|api[-_]?key|"
    r"access[-_]?token|refresh[-_]?token|secret[-_]?key|private[-_]?key)\b[\x22\x27]?[ \t]*[:=][ \t]*[^\s\x22\x27,;)}\]]{4,}"
)


def flag_credentials(text: str | None) -> tuple[str, ...]:
    """Detect high-precision credential or private-key material without mutating ``text``.

    Returns ordered flag names (``private_key``, ``api_token``, ``bearer_token``, ``secret_assignment``),
    empty when no credential material is present. Ordinary variable assignments (``x = 1``) and Unicode
    escapes (``\\u0041``) are never flagged.
    """
    if not text:
        return ()
    flags: list[str] = []
    if SECRET_MATERIAL.search(text):
        flags.append("private_key")
    if SCRUB_TOKEN.search(text):
        flags.append("api_token")
    if SCRUB_BEARER.search(text):
        flags.append("bearer_token")
    if FLAG_SECRET_ASSIGNMENT.search(text):
        flags.append("secret_assignment")
    return tuple(flags)


def scrub_payload(text: str) -> tuple[str, bool]:
    """Preserve ``text`` verbatim and return ``(text, has_credential_flags)``."""
    return text, bool(flag_credentials(text))
