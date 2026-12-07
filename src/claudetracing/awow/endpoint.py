"""Project configuration for the AWOW v2 endpoint and the hooks that trigger the shipper.

One committed file, ``.claudetracing/endpoint.json`` (endpoint URL and the agents whose sessions ship),
and one gitignored file, ``.claudetracing/endpoint.local.json`` (the enrollment token). Headless runs
use ``AWOW_TRACES_ENDPOINT`` / ``AWOW_TRACES_TOKEN`` instead. The MLflow settings in each agent's own
config are untouched, so a project can ship to MLflow, Unity Catalog and AWOW at once.

Hooks: Claude Code ``Stop``/``SubagentStop`` (detached) and ``SessionEnd`` (in line, so a headless
``claude -p`` lands its tail before the machine goes away); Codex lifecycle hooks in
``$CODEX_HOME/hooks.json`` (``SessionStart``, ``Stop``, ``SubagentStop``, ``SessionEnd``, all detached:
Codex gives ``SessionEnd`` at most 3 seconds) beside its legacy ``notify``; a Copilot hooks file; an
Antigravity ``hooks.json`` entry. OpenCode, Pi and Gemini CLI ship through ``traces ship`` sweeps.

Codex runs a user-level hook only after the user approves it in ``/hooks``; ``codex_hook_report``
says which of ours are approved. Until then only ``notify`` (where Codex loads it) ships turns.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlparse

from claudetracing.agy import agy_hooks_path
from claudetracing.awow.registry import HOOKED_AGENTS, SWEPT_AGENTS
from claudetracing.codex import (
    CONFIG_TOML_FILENAME,
    CodexHookState,
    SESSION_END_MAX_TIMEOUT_SEC,
    _write_notify_to_toml,
    codex_home,
    codex_hook_states,
    codex_hooks_enabled,
    codex_hooks_path,
    install_codex_hooks,
    python_command,
    resolve_codex_dir,
)
from claudetracing.copilot import copilot_config_path

CONFIG_DIR = ".claudetracing"
CONFIG_FILE = "endpoint.json"
LOCAL_FILE = "endpoint.local.json"
ENDPOINT_ENV = "AWOW_TRACES_ENDPOINT"
TOKEN_ENV = "AWOW_TRACES_TOKEN"
HOOK_NAME = "awow-traces"
HOOK_MARKER = "ship-hook"
CODEX_NOTIFY = ["traces", "codex-notify"]
# Our Codex hook runs this module; the marker also tells ours apart from a hand-made wrapper that calls
# `traces ship-hook codex` with its own environment, which is left alone.
CODEX_HOOK_MARKER = "-m claudetracing.cli ship-hook codex"
CODEX_HOOK_EVENTS = ("SessionStart", "Stop", "SubagentStop", "SessionEnd")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ALL_AGENTS = HOOKED_AGENTS + SWEPT_AGENTS


@dataclass(frozen=True)
class EndpointConfig:
    endpoint: str
    agents: tuple[str, ...]
    token: str | None
    token_source: str | None


def validate_endpoint(url: str) -> str:
    """An https URL (http only for a loopback host): the bearer token must never cross plain HTTP."""
    parsed = urlparse(url.strip())
    if not parsed.netloc or parsed.scheme not in ("https", "http"):
        raise ValueError(f"endpoint {url!r} is not an http(s) URL")
    if parsed.scheme == "http" and parsed.hostname not in _LOCAL_HOSTS:
        raise ValueError(
            f"endpoint {url!r} must use https (http is allowed for localhost only)"
        )
    return url.strip().rstrip("/")


def config_path(root: Path) -> Path:
    return root / CONFIG_DIR / CONFIG_FILE


def local_path(root: Path) -> Path:
    return root / CONFIG_DIR / LOCAL_FILE


def agents_for(choice: str) -> tuple[str, ...]:
    """``all`` is every agent the endpoint can take (hooked and swept); ``both`` is Claude + Codex."""
    if choice == "all":
        return ALL_AGENTS
    if choice == "both":
        return ("claude", "codex")
    return (choice,)


def load_endpoint_config(root: Path) -> EndpointConfig | None:
    """The project's endpoint, with ``AWOW_TRACES_ENDPOINT``/``AWOW_TRACES_TOKEN`` taking precedence."""
    data: dict = {}
    if config_path(root).exists():
        data = json.loads(config_path(root).read_text(encoding="utf-8"))
    endpoint = os.environ.get(ENDPOINT_ENV) or data.get("endpoint")
    if not endpoint:
        return None
    token, source = os.environ.get(TOKEN_ENV), "env"
    if not token and local_path(root).exists():
        token = json.loads(local_path(root).read_text(encoding="utf-8")).get("token")
        source = "local file"
    agents = tuple(data.get("agents") or ALL_AGENTS)
    return EndpointConfig(
        validate_endpoint(endpoint), agents, token or None, source if token else None
    )


def ship_hook_command(agent: str, *, detach: bool) -> str:
    args = f"{HOOK_MARKER} {agent}" + (" --detach" if detach else "")
    return f"if command -v traces >/dev/null 2>&1; then traces {args}; else uv run traces {args}; fi"


def _owned(hook: Any) -> bool:
    return isinstance(hook, dict) and HOOK_MARKER in str(hook.get("command") or "")


def _install_claude(root: Path) -> list[Path]:
    path = root / ".claude" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    hooks = data.setdefault("hooks", {})
    for event, detach in (
        ("Stop", True),
        ("SubagentStop", True),
        ("SessionEnd", False),
    ):
        blocks = [
            {**b, "hooks": [h for h in b.get("hooks", []) if not _owned(h)]}
            for b in hooks.get(event, [])
            if isinstance(b, dict)
        ]
        blocks = [b for b in blocks if b["hooks"]]
        blocks.append(
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": ship_hook_command("claude", detach=detach),
                    }
                ]
            }
        )
        hooks[event] = blocks
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [path]


def _remove_claude(root: Path) -> bool:
    changed = False
    for name in ("settings.json", "settings.local.json"):
        path = root / ".claude" / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        hooks = data.get("hooks")
        if not isinstance(hooks, dict):
            continue
        for event in list(hooks):
            blocks = hooks[event] if isinstance(hooks[event], list) else []
            kept = []
            for b in blocks:
                if not isinstance(b, dict):
                    kept.append(b)
                    continue
                inner = [h for h in b.get("hooks", []) if not _owned(h)]
                changed |= len(inner) != len(b.get("hooks", []))
                if inner:
                    kept.append({**b, "hooks": inner})
            if kept:
                hooks[event] = kept
            else:
                del hooks[event]
        if not hooks:
            del data["hooks"]
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return changed


def owns_codex_hook(command: str) -> bool:
    return CODEX_HOOK_MARKER in command


def codex_hook_handlers() -> dict[str, dict[str, Any]]:
    """One detached ``ship-hook codex`` handler per lifecycle event. Only ``SessionEnd`` names a
    timeout: Codex caps it at 3 seconds (and defaults to 1), enough to start the background ship. The
    others keep Codex's default."""
    command = python_command(
        "-m", "claudetracing.cli", "ship-hook", "codex", "--detach"
    )
    handlers: dict[str, dict[str, Any]] = {}
    for event in CODEX_HOOK_EVENTS:
        handler: dict[str, Any] = {"type": "command", "command": command}
        if event == "SessionEnd":
            handler["timeout"] = SESSION_END_MAX_TIMEOUT_SEC
        handlers[event] = handler
    return handlers


def codex_hook_report() -> tuple[bool, list[CodexHookState]]:
    """``(hooks feature on, state of each installed claudetracing Codex hook)``."""
    return codex_hooks_enabled(), codex_hook_states(owns_codex_hook)


def codex_hook_lines() -> list[str]:
    """What Codex will run of the claudetracing hooks in ``$CODEX_HOME/hooks.json``."""
    feature_on, states = codex_hook_report()
    path = codex_hooks_path()
    if not states:
        return [
            f"Codex hooks: not installed in {path} (rerun `traces init --endpoint ...`)"
        ]
    lines = [f"Codex hooks ({path}):"]
    if not feature_on:
        lines.append("  [features] hooks = false in config.toml: Codex runs no hooks")
    for state in states:
        mark = state.trust if state.enabled else f"{state.trust}, disabled"
        lines.append(f"  {state.event}: {mark}")
    missing = [e for e in CODEX_HOOK_EVENTS if e not in {s.event for s in states}]
    if missing:
        lines.append(f"  missing: {', '.join(missing)}")
    if any(s.trust != "trusted" for s in states):
        lines.append(
            "  Codex runs an untrusted or modified hook only after you approve it: open `/hooks` in "
            "Codex and trust the claudetracing entries. Until then only the legacy `notify` "
            "(`traces codex-notify`, where Codex loads it) ships finished turns."
        )
    return lines


def _install_codex(root: Path) -> list[Path]:
    """Codex lifecycle hooks in ``$CODEX_HOME/hooks.json`` run ``ship-hook codex`` with the hook's JSON
    on stdin. ``notify`` keeps running ``traces codex-notify``, which hands each turn to ``mlflow-codex``
    when MLflow is configured and ships to AWOW too, so turns ship before the hooks are approved (both
    triggers ship the same streams under one lock; the second finds nothing new). ``$CODEX_HOME`` gets
    the interpreter-pinned notify shim."""
    codex_dir = resolve_codex_dir(root)
    codex_dir.mkdir(parents=True, exist_ok=True)
    project_cfg = codex_dir / CONFIG_TOML_FILENAME
    _write_notify_to_toml(project_cfg, strict_custom=True, notify_cmd=CODEX_NOTIFY)
    home = codex_home()
    if os.environ.get("CODEX_HOME") or home.exists():
        home_cfg = home / CONFIG_TOML_FILENAME
        if home_cfg.resolve() != project_cfg.resolve():
            shim = [sys.executable, "-m", "claudetracing.codex", "notify-hook"]
            _write_notify_to_toml(home_cfg, strict_custom=False, notify_cmd=shim)
    hooks_path, _ = install_codex_hooks(codex_hook_handlers(), owns_codex_hook)
    return [project_cfg, hooks_path]


def _copilot_path(root: Path) -> Path:
    return copilot_config_path(root).with_name(f"{HOOK_NAME}.json")


def _install_copilot(root: Path) -> list[Path]:
    path = _copilot_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "hooks": {
            "Stop": [
                {
                    "type": "command",
                    "command": ship_hook_command("copilot", detach=True),
                }
            ]
        }
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return [path]


def _install_agy(root: Path) -> list[Path]:
    path = agy_hooks_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    command = '[ "${PWD##*/}" = ".agents" ] && cd ..; ' + ship_hook_command(
        "agy", detach=True
    )
    doc[HOOK_NAME] = {
        "enabled": True,
        "Stop": [{"type": "command", "command": command}],
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return [path]


def _remove_agy(root: Path) -> bool:
    path = agy_hooks_path(root)
    if not path.exists():
        return False
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or HOOK_NAME not in doc:
        return False
    del doc[HOOK_NAME]
    if doc:
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    else:
        path.unlink()
    return True


def configure_endpoint(
    root: Path, *, endpoint: str, agents: tuple[str, ...], token: str | None
) -> list[Path]:
    """Write the endpoint config and install a ship hook for each hooked agent. Returns files written."""
    endpoint = validate_endpoint(endpoint)
    written: list[Path] = []
    cfg = config_path(root)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        json.dumps({"endpoint": endpoint, "agents": list(agents)}, indent=2) + "\n",
        encoding="utf-8",
    )
    written.append(cfg)
    if token:
        local = local_path(root)
        local.write_text(
            json.dumps({"token": token}, indent=2) + "\n", encoding="utf-8"
        )
        os.chmod(local, 0o600)
        written.append(local)
    installers = {
        "claude": _install_claude,
        "codex": _install_codex,
        "copilot": _install_copilot,
        "agy": _install_agy,
    }
    for agent in agents:
        if agent in installers:
            written.extend(installers[agent](root))
    return written


def disable_endpoint(root: Path) -> bool:
    """Remove the endpoint config and every project ship hook. Codex's project ``notify`` is cleaned by
    ``disable_codex``; the user-level Codex hooks stay, as the ``$CODEX_HOME`` notify shim does: they
    serve every project and do nothing where no endpoint is configured."""
    changed = _remove_claude(root) | _remove_agy(root)
    for path in (config_path(root), local_path(root), _copilot_path(root)):
        if path.exists():
            path.unlink()
            changed = True
    if (root / CONFIG_DIR).exists() and not any((root / CONFIG_DIR).iterdir()):
        (root / CONFIG_DIR).rmdir()
    return changed
