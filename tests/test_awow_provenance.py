"""Session provenance from real git checkouts, and Claude Code's multi-account config roots.

Every repository here is a real one built with the ``git`` CLI; reflog and commit times are pinned with
``GIT_COMMITTER_DATE`` so "the checkout as it stood when the session started" is checkable: each
checkout is moved on after the session, so a shipper that read today's HEAD would fail these tests.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess

from awow_door import ENROLLMENT_TOKEN
from awow_fixtures import claude_entry, write_jsonl
import pytest

from claudetracing.awow.journal import Journal
from claudetracing.awow.provenance import git_provenance
from claudetracing.awow.readers import agy
from claudetracing.awow.registry import claude_config_roots, discover, readers
from claudetracing.awow.shipper import Shipper, trace_id_for
from claudetracing.awow.wire import DoorClient

T1 = 1796600000  # initial commit on main
T2 = T1 + 1000  # checkout -b feat
T_SESSION = T1 + 2000  # the session starts on feat at commit A
T3 = T1 + 3000  # commit B on feat
T4 = T1 + 4000  # checkout -b later: today's branch
REMOTE = "https://ci-bot:SYNTHETIC@github.com/acme/app.git"


def _iso(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.000Z"
    )


def _git(repo: Path, at: int, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_AUTHOR_DATE": f"@{at} +0000",
        "GIT_COMMITTER_DATE": f"@{at} +0000",
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> dict:
    path = (tmp_path / "app").resolve()
    path.mkdir()
    _git(path, T1, "init", "-q", "-b", "main")
    _git(path, T1, "remote", "add", "origin", REMOTE)
    (path / "f").write_text("a\n", encoding="utf-8")
    _git(path, T1, "add", "f")
    _git(path, T1, "commit", "-qm", "A")
    a = _git(path, T1, "rev-parse", "HEAD")
    _git(path, T2, "checkout", "-q", "-b", "feat")
    (path / "f").write_text("b\n", encoding="utf-8")
    _git(path, T3, "commit", "-qam", "B")
    b = _git(path, T3, "rev-parse", "HEAD")
    _git(path, T4, "checkout", "-q", "-b", "later")
    return {"path": path, "a": a, "b": b}


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return home


def _shipper(door, tmp_path: Path) -> Shipper:
    return Shipper(
        DoorClient(door.endpoint, ENROLLMENT_TOKEN),
        Journal(tmp_path / "j.sqlite"),
        readers(),
    )


def _provenance(door, harness: str, key: str) -> dict:
    session = door.sessions[trace_id_for(harness, key)]
    return {k: session.get(k) for k in ("cwd", "repo_url", "git_branch", "git_sha")}


def test_git_provenance_is_the_checkout_at_session_start(repo):
    path = str(repo["path"])
    assert git_provenance(path, _iso(T_SESSION)) == {
        "repo_url": "https://github.com/acme/app.git",
        "git_branch": "feat",
        "git_sha": repo["a"],
    }
    assert git_provenance(path, _iso(T3 + 1))["git_sha"] == repo["b"]
    # Before the reflog begins the commit is unknown; the branch is the one the first checkout left.
    assert git_provenance(path, _iso(T1 - 1)) == {
        "repo_url": "https://github.com/acme/app.git",
        "git_branch": "main",
    }
    assert git_provenance(str(repo["path"] / "missing"), _iso(T_SESSION)) == {}


def _claude_transcript(projects: Path, cwd: Path, session_id: str) -> Path:
    encoded = re.sub(r"[^A-Za-z0-9]", "-", str(cwd))
    when = _iso(T_SESSION)
    return write_jsonl(
        projects / encoded / f"{session_id}.jsonl",
        [
            claude_entry(
                "user",
                f"{session_id}-u1",
                {"role": "user", "content": "ship it"},
                sessionId=session_id,
                cwd=str(cwd),
                timestamp=when,
            ),
            claude_entry(
                "assistant",
                f"{session_id}-a1",
                {
                    "id": f"msg-{session_id}",
                    "role": "assistant",
                    "model": "claude-opus-5-5",
                    "content": [{"type": "text", "text": "shipped"}],
                },
                sessionId=session_id,
                cwd=str(cwd),
                timestamp=when,
            ),
        ],
    )


def test_claude_sessions_in_every_account_root_ship_with_their_start_commit(
    awow_door, tmp_path, repo, home, monkeypatch
):
    configured = tmp_path / "work-account"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(configured))
    roots = {
        "env": configured,
        "default": home / ".claude",
        "suffixed": home / ".claude-work",
        "accounts": home / ".claude-accounts" / "team",
    }
    for name, root in roots.items():
        _claude_transcript(root / "projects", repo["path"], f"sess-{name}")
    (home / ".claude-accounts" / "empty").mkdir()  # an account root without projects

    assert claude_config_roots() == [r.resolve() for r in roots.values()]
    found = discover("claude", repo["path"])
    assert sorted(s.native_key for s in found) == sorted(f"sess-{n}" for n in roots)

    shipper = _shipper(awow_door, tmp_path)
    for session in found:
        shipper.ship(session)
    for name in roots:
        assert _provenance(awow_door, "claude_code", f"sess-{name}") == {
            "cwd": str(repo["path"]),
            "repo_url": "https://github.com/acme/app.git",
            "git_branch": "feat/x",  # Claude Code's own gitBranch wins over git's answer
            "git_sha": repo["a"],  # not today's HEAD (repo["b"] on `later`)
        }


def test_antigravity_session_gets_its_workspace_and_start_commit(
    awow_door, tmp_path, repo, home
):
    conv = "0c0ffee0-0000-4000-8000-000000000001"
    log = write_jsonl(
        agy.brain_root()
        / conv
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl",
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": _iso(T_SESSION).replace(".000Z", "Z"),
                "content": "<USER_REQUEST>\nship it\n</USER_REQUEST>",
            }
        ],
    )
    write_jsonl(
        agy.history_path(),
        [
            {
                "display": "ship it",
                "timestamp": T_SESSION * 1000,
                "workspace": str(repo["path"]),
                "conversationId": conv,
            }
        ],
    )
    (session,) = discover("agy", repo["path"])
    assert session.path == log
    _shipper(awow_door, tmp_path).ship(session)
    assert _provenance(awow_door, "antigravity", conv) == {
        "cwd": str(repo["path"]),
        "repo_url": "https://github.com/acme/app.git",
        "git_branch": "feat",
        "git_sha": repo["a"],
    }


def test_registration_omits_git_fields_outside_a_checkout(awow_door, tmp_path, home):
    plain = (tmp_path / "plain").resolve()
    plain.mkdir()
    _claude_transcript(home / ".claude" / "projects", plain, "sess-plain")
    (session,) = discover("claude", plain)
    _shipper(awow_door, tmp_path).ship(session)
    registered = awow_door.sessions[trace_id_for("claude_code", "sess-plain")]
    assert registered["cwd"] == str(plain)
    assert not {"repo_url", "git_sha"} & {k for k, v in registered.items() if v}
