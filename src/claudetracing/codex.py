"""Codex CLI tracing configuration following @mlflow/codex conventions, plus the ``$CODEX_HOME``
contracts the AWOW shipper relies on: lifecycle hooks in ``hooks.json`` and the thread index in
``state_<n>.sqlite``.

Upstream contracts (openai/codex ``rust-v0.174.0``):

- ``$CODEX_HOME/hooks.json`` holds ``{"hooks": {<Event>: [{"matcher"?, "hooks": [handler, ...]}]}}``.
  A user-layer hook runs only once it is trusted: ``[hooks.state."<hooks.json>:<event>:<group>:<handler>"]``
  in ``config.toml`` carries a ``trusted_hash`` equal to the hook's current hash. Codex writes it when the
  user approves the hook in ``/hooks``; claudetracing reports the state and never writes it.
- The hash is ``sha256`` over the key-sorted, compact JSON of ``{"event_name": <snake_case event>,
  "matcher"?, "hooks": [<normalized handler>]}``; a command handler is normalized to its ``command``,
  ``timeout`` (600 by default; ``SessionEnd`` 1, capped at 3), ``async`` and any ``statusMessage`` /
  ``onFailure`` / ``additionalContextLimit``.
- The thread index is ``state_5.sqlite`` under ``sqlite_home`` (config) / ``$CODEX_SQLITE_HOME`` /
  ``$CODEX_HOME``: table ``threads`` (``id``, ``rollout_path``, ``source``, ``cwd``, ``created_at_ms``)
  and ``thread_spawn_edges`` (``parent_thread_id``, ``child_thread_id``).
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field
import tomlkit

MLFLOW_CODEX_NOTIFY = ["mlflow-codex", "notify-hook"]
TRACING_CONFIG_FILENAME = "mlflow-tracing.json"
CONFIG_TOML_FILENAME = "config.toml"
HOOKS_JSON_FILENAME = "hooks.json"
SQLITE_HOME_ENV = "CODEX_SQLITE_HOME"
STATE_DB_PATTERN = re.compile(r"state_(\d+)\.sqlite")

# Upstream `hook_event_key_label`: the snake_case event name used in trust keys and hashes.
HOOK_EVENT_KEYS = {
    "PreToolUse": "pre_tool_use",
    "PermissionRequest": "permission_request",
    "PostToolUse": "post_tool_use",
    "PreCompact": "pre_compact",
    "PostCompact": "post_compact",
    "SessionStart": "session_start",
    "SessionEnd": "session_end",
    "UserPromptSubmit": "user_prompt_submit",
    "SubagentStart": "subagent_start",
    "SubagentStop": "subagent_stop",
    "Stop": "stop",
}
# Upstream `normalize_command_hook`: SessionEnd defaults to 1 s and is capped at 3 s, everything else
# defaults to 10 minutes.
HOOK_DEFAULT_TIMEOUT_SEC = 600
SESSION_END_DEFAULT_TIMEOUT_SEC = 1
SESSION_END_MAX_TIMEOUT_SEC = 3
_DEFAULT_ADDITIONAL_CONTEXT_LIMIT = 2500
# Upstream `matcher_pattern_for_event`: these events ignore a group's matcher.
_MATCHERLESS_EVENTS = frozenset({"UserPromptSubmit", "Stop"})


class CodexTracingConfig(BaseModel):
    """Schema for .codex/mlflow-tracing.json consumed by @mlflow/codex."""

    model_config = ConfigDict(populate_by_name=True)

    tracking_uri: str = Field(
        validation_alias=AliasChoices("trackingUri", "tracking_uri"),
        serialization_alias="trackingUri",
    )
    experiment_id: str = Field(
        default="0",
        validation_alias=AliasChoices("experimentId", "experiment_id"),
        serialization_alias="experimentId",
    )
    trace_location: str | None = Field(
        default=None,
        validation_alias=AliasChoices("traceLocation", "trace_location"),
        serialization_alias="traceLocation",
    )
    tracking_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("trackingToken", "tracking_token"),
        serialization_alias="trackingToken",
    )
    sql_warehouse_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("sqlWarehouseId", "sql_warehouse_id"),
        serialization_alias="sqlWarehouseId",
    )


class CodexStatus(BaseModel):
    """Current Codex tracing status."""

    enabled: bool
    tracking_uri: str | None = None
    experiment_id: str | None = None
    trace_location: str | None = None
    sql_warehouse_id: str | None = None
    scope: str = "none"
    config_path: Path | None = None
    binary_installed: bool = False


def codex_home() -> Path:
    """Resolve the user-level Codex home directory ($CODEX_HOME or ~/.codex)."""
    return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))).resolve()


def _user_config() -> dict[str, Any]:
    """``$CODEX_HOME/config.toml`` as plain data ({} when absent)."""
    path = codex_home() / CONFIG_TOML_FILENAME
    if not path.exists():
        return {}
    return _parsed_config(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _parsed_config(path: Path, mtime_ns: int) -> dict[str, Any]:
    """One parse per file version: a ship run asks for the thread index once per stream in a tree."""
    return tomlkit.parse(path.read_text(encoding="utf-8")).unwrap()


def codex_sqlite_home() -> Path:
    """Where Codex keeps its SQLite state: ``sqlite_home`` in config, else ``$CODEX_SQLITE_HOME``,
    else ``$CODEX_HOME`` (upstream ``Config::sqlite_home``)."""
    configured = _user_config().get("sqlite_home")
    raw = str(configured) if configured else os.environ.get(SQLITE_HOME_ENV, "").strip()
    return Path(raw).expanduser().resolve() if raw else codex_home()


def codex_state_db() -> Path | None:
    """The newest ``state_<n>.sqlite`` thread index, or None when this Codex keeps none."""
    home = codex_sqlite_home()
    found = [
        (int(m.group(1)), p)
        for p in (home.glob("state_*.sqlite") if home.is_dir() else [])
        if (m := STATE_DB_PATTERN.fullmatch(p.name))
    ]
    return max(found)[1] if found else None


# ---- Lifecycle hooks: $CODEX_HOME/hooks.json ------------------------------------------------------
def codex_hooks_path() -> Path:
    return codex_home() / HOOKS_JSON_FILENAME


def normalized_command_handler(event: str, handler: dict[str, Any]) -> dict[str, Any]:
    """A command handler as upstream discovery normalizes it before hashing."""
    timeout = handler.get("timeout")
    if event == "SessionEnd":
        timeout = min(
            max(int(timeout or SESSION_END_DEFAULT_TIMEOUT_SEC), 1),
            SESSION_END_MAX_TIMEOUT_SEC,
        )
    else:
        timeout = max(int(timeout or HOOK_DEFAULT_TIMEOUT_SEC), 1)
    command = handler["command"]
    if sys.platform == "win32":
        command = (
            handler.get("commandWindows") or handler.get("command_windows") or command
        )
    normalized: dict[str, Any] = {
        "type": "command",
        "command": command,
        "timeout": timeout,
        "async": bool(handler.get("async", False)),
    }
    if handler.get("statusMessage") is not None:
        normalized["statusMessage"] = handler["statusMessage"]
    if handler.get("onFailure") is not None:
        normalized["onFailure"] = handler["onFailure"]
    limit = handler.get("additionalContextLimit")
    if limit is not None and limit != _DEFAULT_ADDITIONAL_CONTEXT_LIMIT:
        normalized["additionalContextLimit"] = limit
    return normalized


def hook_trust_hash(
    event: str, handler: dict[str, Any], matcher: str | None = None
) -> str:
    """The hash Codex compares against ``trusted_hash`` (upstream ``hook_hash`` +
    ``version_for_toml``)."""
    identity: dict[str, Any] = {
        "event_name": HOOK_EVENT_KEYS[event],
        "hooks": [normalized_command_handler(event, handler)],
    }
    if matcher is not None and event not in _MATCHERLESS_EVENTS:
        identity["matcher"] = matcher
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def hook_key(path: Path, event: str, group: int, handler: int) -> str:
    return f"{path}:{HOOK_EVENT_KEYS[event]}:{group}:{handler}"


@dataclass(frozen=True)
class CodexHookState:
    """One installed handler and whether Codex will run it."""

    event: str
    key: str
    command: str
    current_hash: str
    trust: str  # trusted | untrusted | modified (upstream HookTrustStatus)
    enabled: bool


def _read_hooks_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path} is not a JSON object")
    return doc


def codex_hooks_enabled() -> bool:
    """``[features] hooks`` (stable and on by default since the hooks feature shipped)."""
    features = _user_config().get("features") or {}
    return features.get("hooks", True) is not False


def codex_hook_states(owned: Any) -> list[CodexHookState]:
    """Trust state of every handler in ``$CODEX_HOME/hooks.json`` that ``owned(command)`` claims."""
    path = codex_hooks_path()
    doc = _read_hooks_json(path)
    states = (_user_config().get("hooks") or {}).get("state") or {}
    found = []
    for event, groups in (doc.get("hooks") or {}).items():
        if event not in HOOK_EVENT_KEYS or not isinstance(groups, list):
            continue
        for g, group in enumerate(groups):
            handlers = group.get("hooks") if isinstance(group, dict) else None
            for h, handler in enumerate(handlers or []):
                if not (
                    isinstance(handler, dict)
                    and handler.get("type") == "command"
                    and owned(str(handler.get("command") or ""))
                ):
                    continue
                key = hook_key(path, event, g, h)
                current = hook_trust_hash(event, handler, group.get("matcher"))
                state = states.get(key) or {}
                trusted = state.get("trusted_hash")
                trust = (
                    "untrusted"
                    if not trusted
                    else "trusted"
                    if trusted == current
                    else "modified"
                )
                found.append(
                    CodexHookState(
                        event,
                        key,
                        str(handler["command"]),
                        current,
                        trust,
                        state.get("enabled") is not False,
                    )
                )
    return found


def install_codex_hooks(
    handlers: dict[str, dict[str, Any]], owned: Any
) -> tuple[Path, bool]:
    """Put one handler per event into ``$CODEX_HOME/hooks.json``; returns ``(path, changed)``.

    A handler ``owned(command)`` claims is replaced where it stands, and a missing one is appended as a
    new group, so no other hook's ``<event>:<group>:<handler>`` key moves and no approval is lost.
    """
    path = codex_hooks_path()
    doc = _read_hooks_json(path)
    before = json.dumps(doc, sort_keys=True)
    events = doc.setdefault("hooks", {})
    for event, handler in handlers.items():
        groups = events.setdefault(event, [])
        placed = False
        for group in groups:
            inner = group.get("hooks") if isinstance(group, dict) else None
            for i, existing in enumerate(inner or []):
                if isinstance(existing, dict) and owned(
                    str(existing.get("command") or "")
                ):
                    if placed:
                        raise ValueError(
                            f"{path} has more than one claudetracing {event} hook; keep one"
                        )
                    inner[i] = handler  # type: ignore[index]
                    placed = True
        if not placed:
            groups.append({"hooks": [handler]})
    changed = json.dumps(doc, sort_keys=True) != before
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path, changed


def python_command(*args: str) -> str:
    """A hook command that runs this interpreter, so Codex needs no ``traces`` on its PATH."""
    return " ".join(shlex.quote(a) for a in (sys.executable, *args))


def resolve_codex_dir(
    project_root: Path | None = None, *, project_local: bool = True
) -> Path:
    """Resolve the target .codex directory (project-local ./.codex or ~/.codex)."""
    if project_local:
        root = (project_root or Path.cwd()).resolve()
        return root / ".codex"
    return codex_home()


def is_mlflow_codex_installed() -> bool:
    """Return True if the `mlflow-codex` CLI binary is available on PATH."""
    return shutil.which("mlflow-codex") is not None


def _is_sky_computer_use_notify(notify_value: object) -> bool:
    """Return True if `notify` is Codex Desktop's SkyComputerUseClient wrapper."""
    if not isinstance(notify_value, list) or not notify_value:
        return False
    return "SkyComputerUseClient" in str(notify_value[0])


def _is_owned_notify(notify_value: object) -> bool:
    """Return True if a `notify` array invokes @mlflow/codex or claudetracing.codex."""
    if not isinstance(notify_value, list):
        return False
    items = [str(x) for x in notify_value]
    return any(
        "mlflow-codex" in item
        or "claudetracing.codex" in item
        or item == "codex-notify"
        for item in items
    )


def _write_notify_to_toml(
    config_path: Path,
    *,
    strict_custom: bool = True,
    notify_cmd: list[str] | None = None,
) -> None:
    """Ensure `notify` is configured in a TOML config file."""
    target_cmd = notify_cmd or MLFLOW_CODEX_NOTIFY
    config_path.parent.mkdir(parents=True, exist_ok=True)
    original = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    doc = tomlkit.parse(original) if original.strip() else tomlkit.document()

    existing_notify = doc.get("notify")
    if _is_sky_computer_use_notify(existing_notify):
        items = [str(x) for x in existing_notify]  # type: ignore[union-attr]
        new_items = list(items)
        prev_json = json.dumps(target_cmd)
        if "--previous-notify" in new_items:
            idx = new_items.index("--previous-notify")
            if idx + 1 < len(new_items):
                existing_prev = new_items[idx + 1]
                if _is_owned_notify([existing_prev]):
                    new_items[idx + 1] = prev_json
                elif strict_custom:
                    raise ValueError(
                        f"{config_path} already has a custom `--previous-notify` entry ({existing_prev!r})."
                    )
                else:
                    return
            else:
                new_items.append(prev_json)
        else:
            new_items.extend(["--previous-notify", prev_json])
        doc["notify"] = new_items
        rendered = tomlkit.dumps(doc)
        tomlkit.parse(rendered)
        config_path.write_text(rendered, encoding="utf-8")
        return

    if existing_notify is not None and not _is_owned_notify(existing_notify):
        if strict_custom:
            raise ValueError(
                f"{config_path} already has a custom `notify` entry ({existing_notify!r}). "
                f'Update it manually to: notify = ["mlflow-codex", "notify-hook"]'
            )
        return

    if "notify" in doc:
        doc["notify"] = target_cmd
        rendered = tomlkit.dumps(doc)
    else:
        header_doc = tomlkit.document()
        header_doc.add(
            tomlkit.comment(
                "Added by claudetracing — forwards each Codex turn to MLflow Tracing."
            )
        )
        header_doc.add("notify", target_cmd)
        prefix = tomlkit.dumps(header_doc)
        rendered = f"{prefix}\n{original}" if original.strip() else prefix

    tomlkit.parse(rendered)
    config_path.write_text(rendered, encoding="utf-8")


def configure_codex(
    project_root: Path,
    tracking_uri: str,
    experiment_id: str = "0",
    trace_location: str | None = None,
    *,
    tracking_token: str | None = None,
    sql_warehouse_id: str | None = None,
    project_local: bool = True,
) -> tuple[Path, Path]:
    """Configure Codex CLI tracing in `.codex/config.toml` and `.codex/mlflow-tracing.json`.

    Follows `@mlflow/codex` conventions:
      - Sets `notify = ["mlflow-codex", "notify-hook"]` in `.codex/config.toml` (and
        syncs `$CODEX_HOME/config.toml` so `codex` CLI invokes the hook) while
        preserving comments and existing TOML sections.
      - Refuses to overwrite an unrelated user `notify` command.
      - Writes `trackingUri`, `experimentId`, and for Unity Catalog the resolved three-part
        `traceLocation` and `sqlWarehouseId` to `.codex/mlflow-tracing.json`.

    Returns:
        Tuple of `(config_toml_path, mlflow_tracing_json_path)`.
    """
    codex_dir = resolve_codex_dir(project_root, project_local=project_local)
    codex_dir.mkdir(parents=True, exist_ok=True)

    config_path = codex_dir / CONFIG_TOML_FILENAME
    tracing_path = codex_dir / TRACING_CONFIG_FILENAME

    _write_notify_to_toml(config_path, strict_custom=True)

    # Also ensure $CODEX_HOME/config.toml has the notify hook if CODEX_HOME exists or is set.
    # Use the claudetracing.codex notify-hook shim in $CODEX_HOME so DATABRICKS_CONFIG_PROFILE
    # and MLFLOW_TRACKING_TOKEN are injected before delegating to `mlflow-codex notify-hook`.
    home_dir = codex_home()
    if project_local and (os.environ.get("CODEX_HOME") or home_dir.exists()):
        home_cfg = home_dir / CONFIG_TOML_FILENAME
        if home_cfg.resolve() != config_path.resolve():
            shim_cmd = [sys.executable, "-m", "claudetracing.codex", "notify-hook"]
            _write_notify_to_toml(home_cfg, strict_custom=False, notify_cmd=shim_cmd)

    tracing_cfg = CodexTracingConfig(
        tracking_uri=tracking_uri,
        experiment_id=str(experiment_id),
        trace_location=trace_location,
        tracking_token=tracking_token,
        sql_warehouse_id=sql_warehouse_id,
    )
    tracing_path.write_text(
        json.dumps(
            tracing_cfg.model_dump(by_alias=True, exclude_none=True),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return config_path, tracing_path


def load_codex_tracing_config(
    project_root: Path | None = None,
) -> tuple[CodexTracingConfig | None, str, Path | None]:
    """Load Codex tracing config following @mlflow/codex precedence:
    project-local (./.codex/mlflow-tracing.json) > user (~/.codex/mlflow-tracing.json).
    """
    root = (project_root or Path.cwd()).resolve()
    candidates = [
        ("project", root / ".codex" / TRACING_CONFIG_FILENAME),
        ("user", codex_home() / TRACING_CONFIG_FILENAME),
    ]
    for scope, path in candidates:
        if path.exists():
            try:
                cfg = CodexTracingConfig.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                return cfg, scope, path
            except Exception:
                continue
    return None, "none", None


def get_codex_status(project_root: Path | None = None) -> CodexStatus:
    """Return the current Codex tracing configuration status."""
    cfg, scope, tracing_path = load_codex_tracing_config(project_root)
    binary_ok = is_mlflow_codex_installed()
    if cfg is None or tracing_path is None:
        return CodexStatus(enabled=False, binary_installed=binary_ok)

    config_toml = tracing_path.parent / CONFIG_TOML_FILENAME
    has_hook = False
    if config_toml.exists():
        try:
            doc = tomlkit.parse(config_toml.read_text(encoding="utf-8"))
            has_hook = _is_owned_notify(doc.get("notify"))
        except Exception:
            has_hook = False

    return CodexStatus(
        enabled=bool(cfg.tracking_uri and has_hook),
        tracking_uri=cfg.tracking_uri,
        experiment_id=cfg.experiment_id,
        trace_location=cfg.trace_location,
        sql_warehouse_id=cfg.sql_warehouse_id,
        scope=scope,
        config_path=tracing_path,
        binary_installed=binary_ok,
    )


def _remove_notify_from_toml(config_path: Path) -> bool:
    """Remove owned notify hook (or unchain from SkyComputerUseClient) in a TOML file."""
    if not config_path.exists():
        return False
    try:
        doc = tomlkit.parse(config_path.read_text(encoding="utf-8"))
        existing = doc.get("notify")
        if _is_sky_computer_use_notify(existing) and _is_owned_notify(existing):
            items = [str(x) for x in existing]  # type: ignore[union-attr]
            if "--previous-notify" in items:
                idx = items.index("--previous-notify")
                del items[idx : idx + 2]
                doc["notify"] = items
                config_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
                return True
            return False
        if _is_owned_notify(existing):
            del doc["notify"]
            rendered = tomlkit.dumps(doc).strip()
            if rendered:
                config_path.write_text(rendered + "\n", encoding="utf-8")
            else:
                config_path.unlink()
            return True
    except Exception:
        pass
    return False


def disable_codex(
    project_root: Path | None = None, *, project_local: bool = True
) -> bool:
    """Remove MLflow Codex tracing configuration from .codex/."""
    codex_dir = resolve_codex_dir(project_root, project_local=project_local)
    config_path = codex_dir / CONFIG_TOML_FILENAME
    tracing_path = codex_dir / TRACING_CONFIG_FILENAME

    changed = False
    if tracing_path.exists():
        tracing_path.unlink()
        changed = True

    if _remove_notify_from_toml(config_path):
        changed = True

    return changed


def run_codex_hook(payload: str, project_root: Path | None = None) -> int:
    """Handle one Codex ``notify`` turn: ship it to the AWOW endpoint (when configured) and hand it to
    `mlflow-codex notify-hook` (unless the project ships to AWOW only)."""
    from claudetracing.setup import load_tracing_env

    if not payload or not payload.strip():
        return 0

    data = json.loads(payload)
    data = data if isinstance(data, dict) else {}
    cwd = project_root or (Path(str(data["cwd"])) if data.get("cwd") else None)
    root = (cwd or Path.cwd()).resolve()
    load_tracing_env(root, agent="codex")

    from claudetracing.awow.endpoint import load_endpoint_config

    rc = 0
    endpoint = load_endpoint_config(root)
    if endpoint is not None and "codex" in endpoint.agents:
        from claudetracing.awow.run import NotConfigured, run_ship_hook

        try:
            run_ship_hook("codex", {**data, "cwd": str(root)}, detach=True)
        except NotConfigured as e:
            # MLflow is an independent target: report the AWOW gap and still hand the turn over.
            print(
                f"claudetracing: AWOW shipping skipped for {root}: {e}", file=sys.stderr
            )
            rc = 1

    mlflow_cfg, _, _ = load_codex_tracing_config(root)
    if endpoint is not None and mlflow_cfg is None:
        return rc
    binary = shutil.which("mlflow-codex")
    if not binary:
        return rc

    proc = subprocess.run(
        [binary, "notify-hook", payload],
        cwd=root,
        env=os.environ.copy(),
    )
    return proc.returncode or rc


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "notify-hook":
        args = args[1:]
    payload_arg = args[0] if args else ""
    raise SystemExit(run_codex_hook(payload_arg))
