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
from claudetracing.awow.registry import atif_export, claude_config_roots, readers
from claudetracing.awow.shipper import Shipper, trace_id_for
from claudetracing.awow.wire import DoorClient
from claudetracing.codex import codex_state_db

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
    if path := _newest(
        p
        for root in claude_config_roots()
        for p in (root / "projects").glob("*/*.jsonl")
    ):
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


def _newest_parent(sql: str) -> str | None:
    import sqlite3
    from contextlib import closing

    db = codex_state_db()
    if db is None:
        return None
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
        row = con.execute(sql).fetchone()
    return row[0] if row else None


def test_real_codex_tree_ships_spawned_children_and_reviewers(
    awow_door, tmp_path, monkeypatch
):
    """The newest real thread with a spawned child, and the newest with a guardian reviewer, ship as
    trees: each child registers under its parent with the parent's provenance."""
    monkeypatch.setenv("CODEX_HOME", str(HOME / ".codex"))
    shipper = Shipper(
        DoorClient(awow_door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "j.sqlite"),
        readers(),
    )
    spawned = _newest_parent(
        "SELECT e.parent_thread_id FROM thread_spawn_edges e JOIN threads t "
        "ON t.id = e.parent_thread_id ORDER BY t.created_at_ms DESC LIMIT 1"
    )
    reviewer = _newest_parent(
        'SELECT id FROM threads WHERE source = \'{"subagent":{"other":"guardian"}}\' '
        "ORDER BY created_at_ms DESC LIMIT 1"
    )
    if spawned is None and reviewer is None:
        pytest.skip("no Codex thread index with subagents on this machine")
    roots = []
    if spawned:
        roots.append(spawned)
    if reviewer:
        review_ref = codex.session_ref(codex.find_rollout(reviewer))
        assert review_ref.parent is not None and review_ref.subagent_role == "guardian"
        roots.append(review_ref.parent.native_key)
    for root in roots:
        path = codex.find_rollout(root)
        assert path is not None, root
        reports = shipper.ship(codex.session_ref(path))
        assert not any(r.halted for r in reports)
        children = [r.native_key for r in reports if r.native_key != root]
        assert children, f"{root} shipped without its children"
        for key in children:
            registered = awow_door.sessions[trace_id_for("codex", key)]
            assert registered["parent_id"] and registered["root_id"]
    if reviewer:
        assert trace_id_for("codex", reviewer) in awow_door.sessions
