"""Opt-in smoke test over this machine's real agent stores (CLAUDETRACING_REAL_STORES=1).

The newest session of each harness present on disk goes through the real readers, scrubber and wire
client into the in-process door: nothing leaves the machine and nothing is written next to the
transcripts. It proves the readers accept today's real records without halting; it does not prove the
mono traces-ingest pod accepts them (that pod does not exist yet).
"""

import os
from pathlib import Path

from awow_door import ENROLLMENT_TOKEN
import pytest

from claudetracing.awow import atif
from claudetracing.awow.journal import Journal
from claudetracing.awow.readers import agy, claude, codex, opencode, pi
from claudetracing.awow.registry import atif_export, readers
from claudetracing.awow.shipper import Shipper
from claudetracing.awow.wire import DoorClient

pytestmark = pytest.mark.skipif(
    os.environ.get("CLAUDETRACING_REAL_STORES") != "1",
    reason="reads this machine's real agent transcripts; opt in with CLAUDETRACING_REAL_STORES=1",
)
HOME = Path.home()


def _newest(paths) -> Path | None:
    found = [p for p in paths if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def _sessions(monkeypatch) -> dict:
    monkeypatch.setenv("CODEX_HOME", str(HOME / ".codex"))
    found = {}
    if path := _newest((HOME / ".claude" / "projects").glob("*/*.jsonl")):
        found["claude"] = claude.session_ref(path)
    if path := _newest((HOME / ".codex" / "sessions").glob("*/*/*/rollout-*.jsonl")):
        found["codex"] = codex.session_ref(path)
    if path := _newest(
        agy.brain_root().glob("*/.system_generated/logs/transcript_full.jsonl")
    ):
        found["agy"] = agy.session_ref(path)
    if path := _newest(pi.sessions_root().glob("*/*.jsonl")):
        found["pi"] = pi.session_ref(path)
    if opencode.database().exists():
        import sqlite3
        from contextlib import closing

        with closing(
            sqlite3.connect(f"file:{opencode.database()}?mode=ro", uri=True)
        ) as con:
            row = con.execute(
                "SELECT id FROM session ORDER BY time_updated DESC LIMIT 1"
            ).fetchone()
        if row:
            found["opencode"] = opencode.session_ref(row[0])
    return found


def test_newest_real_session_of_each_harness_ships_without_halting(
    awow_door, tmp_path, monkeypatch, capsys
):
    sessions = _sessions(monkeypatch)
    assert sessions, "no agent stores on this machine"
    shipper = Shipper(
        DoorClient(awow_door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "j.sqlite"),
        readers(),
    )
    for agent, session in sessions.items():
        reports = shipper.ship(session)
        assert not any(r.halted for r in reports), [r.halted for r in reports]
        with capsys.disabled():
            for r in reports:
                print(
                    f"\n[{agent}] {r.harness} {r.steps} steps, {r.batches} batches, "
                    f"{r.blobs_uploaded} blobs (+{r.blobs_reused} reused)"
                )
    for stream in awow_door.streams.values():
        for s in stream.steps:
            body = (s.get("synopsis") or "") + (awow_door.content(s) or "")
            if "PRIVATE KEY-----\n" in body:
                assert s["payload_class"] == "secret_bearing"
    for agent in ("pi", "opencode"):
        if agent in sessions:
            ref = sessions[agent]
            doc = atif_export(
                agent,
                str(ref.path) if agent == "pi" else f"{ref.path}#{ref.native_key}",
            )
            assert atif.validate(doc) == []
