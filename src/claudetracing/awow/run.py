"""Entry points behind ``traces ship`` and ``traces ship-hook``."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any

from claudetracing.awow.endpoint import EndpointConfig, load_endpoint_config
from claudetracing.awow.journal import Journal, default_state_dir
from claudetracing.awow.model import SessionRef
from claudetracing.awow.registry import (
    USER_SCOPED_HOOKS,
    discover,
    hook_project_root,
    readers,
    sessions_from_hook,
)
from claudetracing.awow.shipper import Shipper, StreamReport
from claudetracing.awow.wire import DoorClient

_logger = logging.getLogger(__name__)


class NotConfigured(RuntimeError):
    """The project has no AWOW endpoint, or no token to reach it."""


def log_path() -> Path:
    return default_state_dir() / "awow-ship.log"


def require_config(root: Path) -> EndpointConfig:
    cfg = load_endpoint_config(root)
    if cfg is None:
        raise NotConfigured(
            f"no AWOW endpoint for {root}: run `traces init --endpoint <url>`"
        )
    if not cfg.token:
        raise NotConfigured(
            f"no AWOW token for {cfg.endpoint}: set AWOW_TRACES_TOKEN or rerun "
            "`traces init --endpoint ... --endpoint-token ...`"
        )
    return cfg


def shipper_for(cfg: EndpointConfig, journal: Journal | None = None) -> Shipper:
    assert cfg.token is not None
    return Shipper(DoorClient(cfg.endpoint, cfg.token), journal or Journal(), readers())


def ship_sessions(
    cfg: EndpointConfig,
    sessions: list[SessionRef],
    *,
    seal: bool = False,
    verify: bool = False,
) -> list[StreamReport]:
    shipper = shipper_for(cfg)
    seen: set[tuple[str, str]] = set()
    try:
        reports: list[StreamReport] = []
        for session in sessions:
            reports.extend(shipper.ship(session, seal=seal, verify=verify, seen=seen))
        return reports
    finally:
        shipper.journal.close()


def sweep(
    cfg: EndpointConfig, root: Path, agents: tuple[str, ...]
) -> list[StreamReport]:
    """Ship every local session of ``agents`` under ``root``, replay every stranded batch, and check
    each stream against the door's cursor (re-shipping any tail a failover lost)."""
    sessions = [s for agent in agents for s in discover(agent, root)]
    journal = Journal()
    try:
        known = {(s.harness, s.native_key) for s in sessions}
        for row in journal.streams(cfg.endpoint):
            if (
                journal.pending(cfg.endpoint, row.trace_id)
                and (row.harness, row.native_key) not in known
            ):
                sessions.append(SessionRef(row.harness, row.native_key, Path(row.path)))
    finally:
        journal.close()
    return ship_sessions(cfg, sessions, verify=True)


def describe(report: StreamReport) -> str:
    parts = [f"{report.steps} steps in {report.batches} batches"]
    if report.blobs_uploaded or report.blobs_reused:
        parts.append(
            f"{report.blobs_uploaded} blobs uploaded, {report.blobs_reused} reused"
        )
    if report.replayed:
        parts.append(f"{report.replayed} journaled batches replayed")
    if report.rewound:
        parts.append("re-read from the door's cursor")
    if report.rotated:
        parts.append("source rewritten: new generation")
    if report.sealed:
        parts.append("sealed")
    if report.halted:
        parts.append(f"HALTED: {report.halted}")
    return f"{report.harness} {report.native_key} ({report.trace_id}): " + ", ".join(
        parts
    )


def spawn_detached(args: list[str], root: Path) -> subprocess.Popen:
    """Run ``traces ship ...`` in the background so the agent is not held up by the network.
    Its output goes to ``$XDG_STATE_HOME/claudetracing/awow-ship.log``."""
    log = log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as sink:
        sink.write(
            f"--- {datetime.now(timezone.utc).isoformat()} traces ship {' '.join(args)}\n"
        )
        sink.flush()
        return subprocess.Popen(
            [sys.executable, "-m", "claudetracing.cli", "ship", *args],
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=sink,
            cwd=root,
            start_new_session=sys.platform != "win32",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if sys.platform == "win32"
            else 0,
        )


def run_ship_hook(
    agent: str, payload: dict[str, Any], *, detach: bool
) -> list[StreamReport]:
    """Ship the sessions a harness hook reports on (and their subagents). ``SessionEnd`` seals them.

    A user-level hook (Codex's ``$CODEX_HOME/hooks.json``) fires in every project, so a project with no
    endpoint is simply not shipped. A project-level hook only exists where ``traces init --endpoint``
    put it, so there a missing endpoint or token is an error.
    """
    root = hook_project_root(agent, payload)
    if agent in USER_SCOPED_HOOKS and load_endpoint_config(root) is None:
        _logger.debug(
            "%s hook in %s: no AWOW endpoint here, nothing to ship", agent, root
        )
        return []
    cfg = require_config(root)
    if agent not in cfg.agents:
        return []
    sessions = sessions_from_hook(agent, payload)
    if not sessions:
        _logger.warning(
            "%s hook named no readable transcript: %s", agent, sorted(payload)
        )
        return []
    seal = payload.get("hook_event_name") == "SessionEnd"
    if detach:
        args = ["--agent", agent, "--project", str(root)]
        for session in sessions:
            args += ["--path", str(session.path)]
        spawn_detached(args + (["--seal"] if seal else []), root)
        return []
    return ship_sessions(cfg, sessions, seal=seal)


def parse_hook_input(raw: str) -> dict[str, Any]:
    data = json.loads(raw) if raw.strip() else {}
    if not isinstance(data, dict):
        raise ValueError("hook input is not a JSON object")
    return data
