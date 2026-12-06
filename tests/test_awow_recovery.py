"""Cursor recovery: every way a run can be cut short or the door can lose state, and what the next run does."""

from pathlib import Path

from awow_door import ENROLLMENT_TOKEN
from awow_fixtures import claude_entry, claude_session, write_jsonl
import pytest

from claudetracing.awow.journal import Journal
from claudetracing.awow.readers.claude import session_ref
from claudetracing.awow.registry import readers
from claudetracing.awow.shipper import Shipper, trace_id_for
from claudetracing.awow.wire import DoorClient, DoorError

SPILL = "line\n" * 1000
MAIN = trace_id_for("claude_code", "sess-1")


@pytest.fixture
def session(tmp_path: Path):
    return session_ref(claude_session(tmp_path / "projects", spill_text=SPILL))


def _shipper(door, tmp_path: Path) -> Shipper:
    return Shipper(
        DoorClient(door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "journal.sqlite"),
        readers(),
    )


def _view(door, trace_id: str) -> list[tuple]:
    return [
        (s["seq"], s["kind"], s["synopsis"], door.content(s))
        for s in door.stream(trace_id).steps
    ]


def test_lost_receipt_replays_the_same_operation_and_gets_the_saved_receipt(
    awow_door, tmp_path, session
):
    awow_door.drop_receipts = 1  # the door commits the batch; the answer never arrives
    with pytest.raises(DoorError, match="receipt_lost"):
        _shipper(awow_door, tmp_path).ship(session)
    committed = _view(awow_door, MAIN)
    journal = Journal(tmp_path / "journal.sqlite")
    (pending,) = journal.pending(awow_door.endpoint, MAIN)
    assert (pending.first_seq, pending.next_seq) == (0, len(committed))

    reports = _shipper(awow_door, tmp_path).ship(session)
    assert reports[0].replayed == 1 and reports[0].batches == 0
    assert _view(awow_door, MAIN) == committed, "replay must not duplicate a step"
    assert journal.pending(awow_door.endpoint, MAIN) == []
    assert journal.stream(awow_door.endpoint, MAIN).next_seq == len(committed)


def test_uncommitted_batch_is_sent_by_the_next_run(awow_door, tmp_path, session):
    awow_door.fail_ingests = 1  # e.g. a standby promotion: nothing committed
    with pytest.raises(DoorError, match="unavailable"):
        _shipper(awow_door, tmp_path).ship(session)
    assert awow_door.stream(MAIN).steps == []
    reports = _shipper(awow_door, tmp_path).ship(session)
    assert reports[0].replayed == 1
    assert [s["seq"] for s in awow_door.stream(MAIN).steps] == list(range(7))


def test_failover_that_lost_an_acknowledged_tail_is_reshipped_from_the_transcript(
    awow_door, tmp_path, session
):
    _shipper(awow_door, tmp_path).ship(session)  # batch 1: seqs 0..6
    write_jsonl(
        session.path,
        [
            claude_entry("user", f"t{i}", {"role": "user", "content": f"turn {i}"})
            for i in range(2)
        ],
    )
    _shipper(awow_door, tmp_path).ship(session)  # batch 2: seqs 7..8, acknowledged
    before = _view(awow_door, MAIN)
    awow_door.fail_over(
        MAIN, keep_seq=7
    )  # the async standby was promoted without batch 2

    reports = _shipper(awow_door, tmp_path).ship(
        session, verify=True
    )  # what `traces ship` sweeps do
    assert reports[0].rewound and reports[0].steps == 2
    assert _view(awow_door, MAIN) == before, "the same steps, under the same seqs"


def test_expired_append_token_is_refreshed_once(awow_door, tmp_path, session):
    awow_door.expire_next_ingest = True
    reports = _shipper(awow_door, tmp_path).ship(session)
    assert reports[0].steps == 7 and len(awow_door.stream(MAIN).steps) == 7


def test_rewritten_source_starts_a_new_generation(awow_door, tmp_path, session):
    _shipper(awow_door, tmp_path).ship(session)
    old_generation = awow_door.stream(MAIN).generation
    session.path.write_text("", encoding="utf-8")
    write_jsonl(
        session.path,
        [claude_entry("user", "n1", {"role": "user", "content": "fresh start"})],
    )

    reports = _shipper(awow_door, tmp_path).ship(session)
    assert reports[0].rotated
    latest = awow_door.stream(MAIN)
    assert latest.generation != old_generation
    assert [s["inline_text"] for s in latest.steps] == ["fresh start"]
    # the old generation stays readable
    assert len(awow_door.streams[(MAIN, old_generation)].steps) == 7


def test_a_corrupt_record_halts_the_stream_visibly_after_shipping_what_precedes_it(
    awow_door, tmp_path, session
):
    with open(session.path, "a", encoding="utf-8") as f:
        f.write(
            '{"type": "user", "message": \n'
        )  # torn write, then the harness kept going
    write_jsonl(
        session.path, [claude_entry("user", "z", {"role": "user", "content": "after"})]
    )

    (report, *_) = _shipper(awow_door, tmp_path).ship(session)
    assert report.halted and "not a JSON record" in report.halted
    # everything before the bad record landed
    assert len(awow_door.stream(MAIN).steps) == 7

    (again, *_) = _shipper(awow_door, tmp_path).ship(session)
    assert again.halted == report.halted and again.steps == 0
    counts = Journal(tmp_path / "journal.sqlite").counts(awow_door.endpoint)
    assert counts["halted"] == 1


def test_a_partial_last_line_waits_for_its_newline(awow_door, tmp_path, session):
    _shipper(awow_door, tmp_path).ship(session)
    entry = claude_entry("user", "p", {"role": "user", "content": "half"})
    import json

    line = json.dumps(entry)
    with open(session.path, "a", encoding="utf-8") as f:
        f.write(line[:20])
    (report, *_) = _shipper(awow_door, tmp_path).ship(session)
    assert report.steps == 0
    with open(session.path, "a", encoding="utf-8") as f:
        f.write(line[20:] + "\n")
    (report, *_) = _shipper(awow_door, tmp_path).ship(session)
    assert (
        report.steps == 1 and awow_door.stream(MAIN).steps[-1]["inline_text"] == "half"
    )


def test_a_late_parent_step_is_backfilled_onto_the_child(awow_door, tmp_path):
    """The parent is registered but its spawning call has not shipped when the subagent ships first;
    the child's parent_step_seq is filled in on a later run and re-registered with the door."""
    transcript = claude_session(tmp_path / "projects", spill_text=SPILL)
    lines = transcript.read_text(encoding="utf-8").splitlines(keepends=True)
    transcript.write_text(
        "".join(lines[:2]), encoding="utf-8"
    )  # only the prompt and the thinking so far
    session = session_ref(transcript)
    shipper = _shipper(awow_door, tmp_path)
    child = readers()["claude_code"].children(session)[0]
    child_id = trace_id_for("claude_code", child.native_key)

    shipper.ship(session)  # registers the parent and ships the child alongside it
    row = shipper.journal.stream(awow_door.endpoint, child_id)
    assert row.parent_id == MAIN and row.parent_step_seq is None
    assert awow_door.sessions[child_id].get("parent_step_seq") is None

    with open(transcript, "a", encoding="utf-8") as f:
        f.write("".join(lines[2:]))
    shipper.ship(session)
    assert shipper.journal.stream(awow_door.endpoint, child_id).parent_step_seq == 3
    assert awow_door.sessions[child_id]["parent_step_seq"] == 3
