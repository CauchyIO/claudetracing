"""Client-side scrubbing (uc_traces parity) and spill resolution (which files may be read and shipped)."""

import os
from pathlib import Path
import re

import pytest

from claudetracing.awow.readers.claude import ClaudeReader, session_ref
from claudetracing.awow.readers.spill import resolve
from claudetracing.awow.scrub import (
    FIELD_MARKER,
    KEY_MARKER,
    flag_credentials,
    scrub_credentials,
    scrub_payload,
)
from awow_fixtures import claude_entry, write_jsonl

# uc_traces scripts/trace_contract.py SYNTHETIC_CANARIES, assembled from parts as there.
CANARIES = (
    "dapi" + "0f1c7e00" * 4,
    "ghp_" + "SYNTHETICCANARY" + "0" * 21,
    "Bearer synthetic.canary-token-0001",
    "SYNTHETIC_DB_PASSWORD=synthetic canary two words",
)


# ---- the cases uc_traces' own tests assert, verbatim ---------------------------------------------------
@pytest.mark.parametrize("canary", CANARIES)
def test_every_uc_traces_canary_is_removed(canary):
    scrubbed = scrub_credentials(f"note: {canary} end")
    assert canary not in scrubbed
    secret_part = canary.split("=")[-1].split(" ", 1)[-1]
    assert secret_part not in scrubbed, "the secret part is gone, not just the label"


def test_uc_traces_acceptance_cases():
    assert "fixture.token-value" not in scrub_credentials("Bearer fixture.token-value")
    assert "two words" not in scrub_credentials('{"client_secret":"fixture two words"}')
    assert "fixture-value" not in scrub_credentials(
        "export ORDINARY_NAME=fixture-value"
    )
    assert scrub_credentials("-----BEGIN EXAMPLE PRIVATE KEY-----\nabc") == KEY_MARKER
    assert scrub_credentials("payload \\u0041 escaped") == KEY_MARKER
    assert scrub_credentials("line one\npassword: hunter2\nline three") == FIELD_MARKER
    assert scrub_credentials("line one\nline two") == "line one\nline two"
    assert scrub_credentials("ran 12 tests in 3s") == "ran 12 tests in 3s"
    assert scrub_credentials(None) is None


# ---- payload-level credential flagging (verbatim text, zero x = 1 clobbering) --------------------------
@pytest.mark.parametrize("canary", CANARIES)
def test_every_canary_is_flagged_without_mutating_payload_text(canary):
    raw = f"note: {canary} end\n"
    preserved, flagged = scrub_payload(raw)
    assert preserved == raw and flagged
    assert flag_credentials(raw)


def test_ordinary_code_assignments_and_unicode_escapes_are_never_flagged():
    code = "def foo():\n    x = 1\n    export ORDINARY_NAME=fixture-value\n    msg = 'payload \\\\u0041'\n"
    preserved, flagged = scrub_payload(code)
    assert preserved == code and not flagged
    assert flag_credentials(code) == ()


def test_pem_blocks_and_tokens_are_flagged_verbatim():
    body = "\n".join(["MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"] * 5)
    text = f"cat key.pem\n-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----\ndone\n"
    preserved, flagged = scrub_payload(text)
    assert flagged and preserved == text
    assert flag_credentials(text) == ("private_key",)
    assert flag_credentials("ok " + CANARIES[0]) == ("api_token",)
    assert flag_credentials(CANARIES[2]) == ("bearer_token",)
    assert flag_credentials(CANARIES[3]) == ("secret_assignment",)


# ---- spill resolution --------------------------------------------------------------------------------
NAME = re.compile(r"[a-z0-9]+\.txt")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    d = tmp_path / "session" / "tool-results"
    d.mkdir(parents=True)
    return d


def test_a_spill_under_its_root_is_read(root):
    (root / "abc.txt").write_text("full", encoding="utf-8")
    spill = resolve(str(root / "abc.txt"), root, NAME)
    assert (spill.text, spill.size, spill.reason) == ("full", 4, None)
    assert resolve(f"file://{root / 'abc.txt'}", root, NAME).text == "full"


def test_a_transcript_cannot_name_a_file_outside_the_spill_root(root, tmp_path):
    secret = tmp_path / "id.txt"
    secret.write_text("PRIVATE", encoding="utf-8")
    assert resolve(str(secret), root, NAME).reason == "spill_outside_root"
    assert (
        resolve(str(root / ".." / ".." / "id.txt"), root, NAME).reason
        == "spill_outside_root"
    )


def test_a_symlinked_spill_is_refused(root, tmp_path):
    target = tmp_path / "id.txt"
    target.write_text("PRIVATE", encoding="utf-8")
    os.symlink(target, root / "link.txt")
    spill = resolve(str(root / "link.txt"), root, NAME)
    assert spill.text is None and spill.reason.startswith("spill_refused")


def test_unexpected_names_missing_files_and_binary_spills_are_reported(root):
    assert resolve(str(root / "x.sh"), root, NAME).reason == "spill_name_refused"
    assert resolve(str(root / "gone.txt"), root, NAME).reason == "spill_missing"
    (root / "pdf.txt").write_bytes(b"%PDF-1.7\xff\xfe\x00")
    spill = resolve(str(root / "pdf.txt"), root, NAME)
    assert (spill.text, spill.size, spill.reason) == (
        None,
        11,
        "binary_spill_not_shipped",
    )


def test_claude_mcp_spill_named_only_in_the_result_text_is_resolved(tmp_path):
    proj = tmp_path / "projects" / "-p"
    spill = proj / "s2" / "tool-results" / "mcp-github-search-1764000000000-ab12cd.txt"
    spill.parent.mkdir(parents=True)
    spill.write_text('{"items": ' + "[1]" * 1000 + "}", encoding="utf-8")
    text = (
        "Error: result (60,709 characters) exceeds maximum allowed tokens. Output has been saved to "
        f"{spill}.\nFormat: JSON with schema: {{items}}\nUse jq to make structured queries"
    )
    transcript = write_jsonl(
        proj / "s2.jsonl",
        [
            claude_entry(
                "user",
                "u",
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_m",
                            "content": text,
                        }
                    ],
                },
                toolUseResult=text,
            )
        ],
    )
    (chunk,) = list(ClaudeReader().read(session_ref(transcript), {}))
    (draft,) = chunk.drafts
    assert (
        draft.text == spill.read_text()
        and draft.attributes["spill"]["name"] == spill.name
    )


def test_claude_spill_that_was_deleted_keeps_the_preview_and_says_so(tmp_path):
    proj = tmp_path / "projects" / "-p"
    (proj / "s3" / "tool-results").mkdir(parents=True)
    gone = proj / "s3" / "tool-results" / "zzz.txt"
    transcript = write_jsonl(
        proj / "s3.jsonl",
        [
            claude_entry(
                "user",
                "u",
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t",
                            "content": "preview",
                        }
                    ],
                },
                toolUseResult={"persistedOutputPath": str(gone)},
            )
        ],
    )
    (chunk,) = list(ClaudeReader().read(session_ref(transcript), {}))
    assert (chunk.drafts[0].text, chunk.drafts[0].truncation_reason) == (
        "preview",
        "spill_missing",
    )
