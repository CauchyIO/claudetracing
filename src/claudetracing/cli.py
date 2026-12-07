"""CLI entry point for Claude Code, Codex, Copilot, and Antigravity (agy) MLflow tracing."""

from datetime import datetime
from pathlib import Path
from typing import cast

import typer

from claudetracing import __version__

app = typer.Typer(
    help="Standardized tracing setup and CLI for Claude Code, Codex, GitHub Copilot, and Antigravity (agy): "
    "MLflow, Unity Catalog, and the AWOW v2 trace endpoint (which also takes OpenCode, Pi and Gemini CLI)."
)
codex_app = typer.Typer(help="Configure Codex CLI tracing (@mlflow/codex conventions)")
app.add_typer(codex_app, name="codex")
copilot_app = typer.Typer(help="Configure GitHub Copilot (CLI / VS Code) tracing")
app.add_typer(copilot_app, name="copilot")
agy_app = typer.Typer(help="Configure Google Antigravity (agy) tracing")
app.add_typer(agy_app, name="agy")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"claudetracing {__version__}")
        raise typer.Exit()


@app.callback()
def _main_callback(
    version: bool | None = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the claudetracing version and exit.",
    ),
) -> None:
    """Standardized MLflow tracing setup and CLI for coding agents."""


@app.command("version")
def version_cmd() -> None:
    """Show the claudetracing version."""
    typer.echo(f"claudetracing {__version__}")


# Options shared by `traces init` and `traces codex|copilot|agy init`.
_AGENT_OPT = typer.Option(
    None,
    "--agent",
    "-a",
    help="Agent(s) to configure: 'all', 'both', 'claude', 'codex', 'copilot', or 'agy' (prompted if omitted).",
)
_TRACKING_URI_OPT = typer.Option(
    None,
    "--tracking-uri",
    "-u",
    help="MLflow tracking URI (e.g., 'databricks', 'http://localhost:5000', 'https://mlflow.example.com').",
)
_PROFILE_OPT = typer.Option(
    None, "--profile", "-p", help="Databricks CLI/OAuth profile from ~/.databrickscfg."
)
_SPN_OPT = typer.Option(
    False,
    "--spn",
    help="Configure headless service-principal auth (credentials come from DATABRICKS_HOST/CLIENT_ID/CLIENT_SECRET).",
)
_EXPERIMENT_OPT = typer.Option(
    None,
    "--experiment",
    "-e",
    help="MLflow experiment name or Databricks workspace path.",
)
_EXPERIMENT_ID_OPT = typer.Option(
    None, "--experiment-id", help="Explicit MLflow experiment ID."
)
_TOKEN_OPT = typer.Option(
    None,
    "--token",
    help="Bearer token (MLFLOW_TRACKING_TOKEN) for a self-hosted MLflow server.",
)
_TRACE_LOCATION_OPT = typer.Option(
    None,
    "--trace-location",
    help="Unity Catalog trace location 'catalog.schema[.table_prefix]'. Two parts use the experiment ID as the prefix.",
)
_SQL_WAREHOUSE_OPT = typer.Option(
    None,
    "--sql-warehouse-id",
    help="SQL warehouse for Unity Catalog provisioning and reads (default: $MLFLOW_TRACING_SQL_WAREHOUSE_ID, project config, or auto-discovered).",
)
_ENDPOINT_OPT = typer.Option(
    None,
    "--endpoint",
    help="AWOW v2 trace endpoint (e.g. https://traces.mesh:8444/api/v2/traces). Alone it configures AWOW only; with MLflow flags, both.",
)
_ENDPOINT_TOKEN_OPT = typer.Option(
    None,
    "--endpoint-token",
    help="AWOW enrollment token, stored in the gitignored .claudetracing/endpoint.local.json (or set $AWOW_TRACES_TOKEN).",
)
_YES_OPT = typer.Option(
    False,
    "--yes",
    "-y",
    help="Skip interactive prompts and use supplied flags or defaults.",
)


def _normalize_agent(agent: str | None) -> str | None:
    from claudetracing.setup import VALID_AGENTS

    normalized = {"ghcp": "copilot", "antigravity": "agy"}.get(agent or "", agent)
    if normalized is not None and normalized not in VALID_AGENTS:
        raise typer.BadParameter(
            f"Invalid --agent value. Choose from: {', '.join(VALID_AGENTS)}"
        )
    return normalized


@app.command()
def init(
    agent: str | None = _AGENT_OPT,
    tracking_uri: str | None = _TRACKING_URI_OPT,
    profile: str | None = _PROFILE_OPT,
    spn: bool = _SPN_OPT,
    experiment: str | None = _EXPERIMENT_OPT,
    experiment_id: str | None = _EXPERIMENT_ID_OPT,
    token: str | None = _TOKEN_OPT,
    trace_location: str | None = _TRACE_LOCATION_OPT,
    sql_warehouse_id: str | None = _SQL_WAREHOUSE_OPT,
    endpoint: str | None = _ENDPOINT_OPT,
    endpoint_token: str | None = _ENDPOINT_TOKEN_OPT,
    yes: bool = _YES_OPT,
):
    """Initialize tracing for coding agents in the current project (MLflow, Unity Catalog and/or AWOW)."""
    from claudetracing.setup import AgentChoice, run_setup

    raise SystemExit(
        run_setup(
            spn=spn,
            agent=cast(AgentChoice | None, _normalize_agent(agent)),
            tracking_uri=tracking_uri,
            profile=profile,
            experiment=experiment,
            experiment_id=experiment_id,
            tracking_token=token,
            trace_location=trace_location,
            sql_warehouse_id=sql_warehouse_id,
            endpoint=endpoint,
            endpoint_token=endpoint_token,
            yes=yes,
        )
    )


def _single_agent_init(
    target_agent: str,
    label: str,
    target_dir_desc: str,
    experiment: str | None,
    experiment_id: str | None,
    tracking_uri: str | None,
    profile: str | None,
    trace_location: str | None,
    yes: bool,
    *,
    token: str | None = None,
    spn: bool = False,
    sql_warehouse_id: str | None = None,
    endpoint: str | None = None,
    endpoint_token: str | None = None,
) -> None:
    from claudetracing.setup import LOCAL_DEFAULT_URI, AgentChoice, run_setup

    if profile and tracking_uri:
        raise typer.BadParameter("Use --profile or --tracking-uri, not both")

    mlflow_flags = bool(
        spn
        or profile
        or tracking_uri
        or trace_location
        or experiment
        or experiment_id
        or token
    )
    if endpoint and not mlflow_flags:
        if not yes:
            typer.echo(f"Project: {Path.cwd().resolve()}\nAWOW endpoint: {endpoint}")
            typer.confirm(f"Ship {label} sessions to this endpoint?", abort=True)
        raise SystemExit(
            run_setup(
                agent=cast(AgentChoice, target_agent),
                endpoint=endpoint,
                endpoint_token=endpoint_token,
                yes=True,
            )
        )

    is_dbx = bool(
        spn
        or profile
        or trace_location
        or (tracking_uri or "").startswith("databricks")
    )
    default_uri = "databricks" if trace_location else LOCAL_DEFAULT_URI
    uri = "databricks" if spn else (None if profile else (tracking_uri or default_uri))
    project_name = Path.cwd().resolve().name
    default_exp = f"/Workspace/Shared/{project_name}" if is_dbx else project_name
    # An ID-only call must not invent a name: the server's name for that ID is used.
    display_exp = experiment or (
        f"(experiment ID {experiment_id})" if experiment_id else default_exp
    )
    if not yes:
        target_uri = f"databricks://{profile}" if profile else uri
        typer.echo(
            f"Project: {Path.cwd().resolve()}\nExperiment: {display_exp}\nTracking URI: {target_uri}"
        )
        if trace_location:
            typer.echo(f"Trace location: {trace_location}")
        if endpoint:
            typer.echo(f"AWOW endpoint: {endpoint}")
        typer.confirm(f"Configure {label} tracing in {target_dir_desc}?", abort=True)

    raise SystemExit(
        run_setup(
            spn=spn,
            agent=cast(AgentChoice, target_agent),
            tracking_uri=uri,
            profile=profile,
            experiment=experiment or (None if experiment_id else default_exp),
            experiment_id=experiment_id,
            tracking_token=token,
            trace_location=trace_location,
            sql_warehouse_id=sql_warehouse_id,
            endpoint=endpoint,
            endpoint_token=endpoint_token,
            yes=yes,
        )
    )


def _register_single_agent_init(
    sub_app: typer.Typer, agent: str, label: str, target_dir_desc: str, doc: str
) -> None:
    def command(
        experiment: str | None = _EXPERIMENT_OPT,
        experiment_id: str | None = _EXPERIMENT_ID_OPT,
        tracking_uri: str | None = _TRACKING_URI_OPT,
        profile: str | None = _PROFILE_OPT,
        trace_location: str | None = _TRACE_LOCATION_OPT,
        sql_warehouse_id: str | None = _SQL_WAREHOUSE_OPT,
        token: str | None = _TOKEN_OPT,
        spn: bool = _SPN_OPT,
        endpoint: str | None = _ENDPOINT_OPT,
        endpoint_token: str | None = _ENDPOINT_TOKEN_OPT,
        yes: bool = _YES_OPT,
    ) -> None:
        _single_agent_init(
            agent,
            label,
            target_dir_desc,
            experiment,
            experiment_id,
            tracking_uri,
            profile,
            trace_location,
            yes,
            token=token,
            spn=spn,
            sql_warehouse_id=sql_warehouse_id,
            endpoint=endpoint,
            endpoint_token=endpoint_token,
        )

    command.__doc__ = doc
    sub_app.command("init")(command)


_register_single_agent_init(
    codex_app,
    "codex",
    "Codex",
    "./.codex/",
    "Configure Codex CLI tracing (.codex/config.toml and .codex/mlflow-tracing.json).",
)
_register_single_agent_init(
    copilot_app,
    "copilot",
    "GitHub Copilot",
    "./.github/hooks/",
    "Configure GitHub Copilot tracing (.github/hooks/mlflow-tracing.json).",
)
_register_single_agent_init(
    agy_app,
    "agy",
    "Antigravity (agy)",
    "./.agents/",
    "Configure Google Antigravity (agy) tracing (.agents/hooks.json and .agents/mlflow-tracing.json).",
)


@app.command("copilot-hook", hidden=True)
def copilot_hook_cmd(
    event: str = typer.Argument("stop", help="Hook event: 'stop' or 'session-start'"),
):
    """Internal hook handler invoked by GitHub Copilot (.github/hooks/mlflow-tracing.json)."""
    from claudetracing.copilot import run_copilot_session_start, run_copilot_stop

    if event == "session-start":
        run_copilot_session_start()
    else:
        run_copilot_stop()


@app.command("agy-hook", hidden=True)
def agy_hook_cmd():
    """Internal hook handler invoked by Google Antigravity (.agents/hooks.json)."""
    from claudetracing.agy import run_agy_stop

    run_agy_stop()


def _awow_logging() -> None:
    import logging
    import sys

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger = logging.getLogger("claudetracing.awow")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@app.command()
def ship(
    agent: list[str] = typer.Option(
        [],
        "--agent",
        "-a",
        help="Agent(s) to sweep: claude, codex, copilot, agy, opencode, pi, gemini (default: the project's endpoint agents).",
    ),
    path: list[str] = typer.Option(
        [],
        "--path",
        help="Ship these session files, in order (with exactly one --agent); OpenCode sessions are <opencode.db>#<ses_id>.",
    ),
    project: Path | None = typer.Option(
        None,
        "--project",
        help="Project root whose endpoint config and sessions to use (default: cwd).",
    ),
    seal: bool = typer.Option(
        False, "--seal", help="Mark the shipped session as ended."
    ),
):
    """Ship local agent sessions to the AWOW v2 endpoint (new bytes only; stranded batches are replayed)."""
    from claudetracing.awow.endpoint import ALL_AGENTS
    from claudetracing.awow.registry import session_from_path
    from claudetracing.awow.run import (
        NotConfigured,
        describe,
        require_config,
        ship_sessions,
        sweep,
    )

    _awow_logging()
    root = (project or Path.cwd()).resolve()
    unknown = [a for a in agent if a not in ALL_AGENTS]
    if unknown:
        raise typer.BadParameter(
            f"Unknown agent(s) {unknown}. Choose from: {', '.join(ALL_AGENTS)}"
        )
    try:
        cfg = require_config(root)
    except NotConfigured as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e
    if path:
        if len(agent) != 1:
            raise typer.BadParameter("--path needs exactly one --agent")
        reports = ship_sessions(
            cfg, [session_from_path(agent[0], Path(p)) for p in path], seal=seal
        )
    else:
        reports = sweep(cfg, root, tuple(agent) or cfg.agents)
    for report in reports:
        typer.echo(describe(report))
    if not reports:
        typer.echo("Nothing to ship.")
    if any(r.halted for r in reports):
        raise typer.Exit(1)


@app.command("ship-hook", hidden=True)
def ship_hook_cmd(
    agent: str = typer.Argument(..., help="claude, codex, copilot or agy"),
    detach: bool = typer.Option(
        False, "--detach", help="Ship in a background process."
    ),
):
    """Internal hook handler: ship the session a harness hook reports on."""
    import sys

    from claudetracing.awow.run import (
        NotConfigured,
        describe,
        parse_hook_input,
        run_ship_hook,
    )

    _awow_logging()
    try:
        reports = run_ship_hook(
            agent, parse_hook_input(sys.stdin.read()), detach=detach
        )
    except NotConfigured as e:
        typer.echo(f"claudetracing: {e}", err=True)
        raise typer.Exit(1) from e
    for report in reports:
        typer.echo(describe(report), err=True)
    # Antigravity and Copilot read a decision from a Stop hook's stdout, as their MLflow hooks print.
    if agent == "agy":
        typer.echo('{"decision": "stop"}')
    elif agent == "copilot":
        typer.echo('{"continue": true}')
    if any(r.halted for r in reports):
        raise typer.Exit(1)


@app.command("codex-notify", hidden=True)
def codex_notify_cmd(
    payload: str = typer.Argument("", help="The JSON Codex appends to `notify`."),
):
    """Internal Codex notify handler: AWOW shipping plus the @mlflow/codex hand-off."""
    from claudetracing.codex import run_codex_hook

    raise SystemExit(run_codex_hook(payload))


@app.command("atif")
def atif_cmd(
    agent: str = typer.Option(..., "--agent", "-a", help="opencode, pi or gemini"),
    session: str = typer.Argument(
        ...,
        help="Pi or Gemini CLI session file, or OpenCode <opencode.db>#<ses_id> (or ses_<id>).",
    ),
):
    """Print one OpenCode, Pi or Gemini CLI session as an ATIF v1.8 trajectory (validated)."""
    import json

    from claudetracing.awow.atif import validate
    from claudetracing.awow.registry import atif_export

    try:
        doc = atif_export(agent, session)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    errors = validate(doc)
    if errors:
        for error in errors:
            typer.echo(f"ATIF: {error}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(doc, indent=2, ensure_ascii=False))


def _echo_uc(trace_location: str | None, sql_warehouse_id: str | None) -> None:
    if trace_location:
        parts = trace_location.split(".")
        note = (
            ""
            if len(parts) == 3
            else " (two-part legacy value; rerun `traces init --trace-location` to resolve the prefix)"
        )
        typer.echo(f"  Trace location: {trace_location}{note}")
    if sql_warehouse_id:
        typer.echo(f"  SQL warehouse: {sql_warehouse_id}")


@app.command()
def status():
    """Show current MLflow tracing status for Claude Code, Codex, Copilot, and Antigravity (agy)."""
    from claudetracing.setup import get_all_agent_statuses

    root = Path.cwd().resolve()
    claude_st, codex_st, copilot_st, agy_st = get_all_agent_statuses(root)

    typer.echo(f"Project: {root}\n")

    if claude_st["enabled"]:
        typer.echo("Claude Code: enabled")
        typer.echo(f"  Tracking URI: {claude_st['tracking_uri']}")
        if claude_st["profile"]:
            typer.echo(f"  Databricks profile: {claude_st['profile']} (via .local)")
        if claude_st["experiment_name"]:
            typer.echo(f"  Experiment name: {claude_st['experiment_name']}")
        if claude_st["experiment_id"]:
            typer.echo(f"  Experiment ID: {claude_st['experiment_id']}")
        _echo_uc(claude_st["trace_location"], claude_st["sql_warehouse_id"])
    else:
        typer.echo("Claude Code: not configured")

    typer.echo("")
    if codex_st.enabled:
        typer.echo(f"Codex: enabled ({codex_st.scope} scope)")
        typer.echo(f"  Tracking URI: {codex_st.tracking_uri}")
        typer.echo(f"  Experiment ID: {codex_st.experiment_id}")
        _echo_uc(codex_st.trace_location, codex_st.sql_warehouse_id)
        if not codex_st.binary_installed:
            typer.echo(
                "  Warning: `mlflow-codex` not found on PATH (run `npm install -g @mlflow/codex`)"
            )
    else:
        typer.echo("Codex: not configured")

    typer.echo("")
    if copilot_st.enabled:
        typer.echo("GitHub Copilot: enabled")
        typer.echo(f"  Tracking URI: {copilot_st.tracking_uri}")
        if copilot_st.experiment_name:
            typer.echo(f"  Experiment name: {copilot_st.experiment_name}")
        if copilot_st.experiment_id:
            typer.echo(f"  Experiment ID: {copilot_st.experiment_id}")
        _echo_uc(copilot_st.trace_location, copilot_st.sql_warehouse_id)
    else:
        typer.echo("GitHub Copilot: not configured")

    typer.echo("")
    if agy_st.enabled:
        typer.echo("Antigravity (agy): enabled")
        typer.echo(f"  Tracking URI: {agy_st.tracking_uri}")
        if agy_st.experiment_name:
            typer.echo(f"  Experiment name: {agy_st.experiment_name}")
        if agy_st.experiment_id:
            typer.echo(f"  Experiment ID: {agy_st.experiment_id}")
        _echo_uc(agy_st.trace_location, agy_st.sql_warehouse_id)
    else:
        typer.echo("Antigravity (agy): not configured")

    from claudetracing.awow.endpoint import load_endpoint_config

    typer.echo("")
    endpoint = load_endpoint_config(root)
    if endpoint is None:
        typer.echo("AWOW endpoint: not configured")
        return
    from claudetracing.awow.journal import Journal

    typer.echo(f"AWOW endpoint: {endpoint.endpoint}")
    typer.echo(f"  Agents: {', '.join(endpoint.agents)}")
    typer.echo(
        f"  Token: {'from ' + endpoint.token_source if endpoint.token_source else 'MISSING (set AWOW_TRACES_TOKEN)'}"
    )
    if "codex" in endpoint.agents:
        from claudetracing.awow.endpoint import codex_hook_lines

        for line in codex_hook_lines():
            typer.echo(f"  {line}")
    journal = Journal()
    try:
        counts = journal.counts(endpoint.endpoint)
        typer.echo(
            f"  Journal: {counts['streams']} streams, {counts['sealed']} sealed, "
            f"{counts['pending']} batches awaiting a receipt, {counts['halted']} halted"
        )
        for row in journal.streams(endpoint.endpoint):
            if row.halted:
                typer.echo(f"  HALTED {row.harness} {row.native_key}: {row.halted}")
    finally:
        journal.close()


@app.command()
def disable():
    """Disable MLflow tracing for all coding agents in the current project."""
    from claudetracing.setup import disable_all_project_tracing

    removed = disable_all_project_tracing(Path.cwd().resolve())
    if not any(removed.values()):
        typer.echo("No tracing configuration found in this project.")
        return

    if removed["claude"]:
        typer.echo("Disabled Claude Code tracing.")
    if removed["codex"]:
        typer.echo("Disabled Codex tracing.")
    if removed["copilot"]:
        typer.echo("Disabled GitHub Copilot tracing.")
    if removed["agy"]:
        typer.echo("Disabled Antigravity (agy) tracing.")
    if removed["awow"]:
        typer.echo("Disabled AWOW endpoint shipping.")


@app.command()
def search(
    experiment: str | None = typer.Option(
        None, "-e", "--experiment", help="Experiment name"
    ),
    experiment_id: str | None = typer.Option(
        None, "--experiment-id", help="Experiment ID"
    ),
    limit: int = typer.Option(10, "-l", "--limit", help="Max traces to return"),
    hours: int | None = typer.Option(None, help="Search last N hours"),
    since: str | None = typer.Option(None, help="Search since datetime (ISO format)"),
    format: str = typer.Option(
        "summary", "-f", "--format", help="Output: summary|json|context|tools"
    ),
    trace_id: str | None = typer.Option(
        None, "--trace-id", help="Get specific trace by ID"
    ),
    trace_location: str | None = typer.Option(
        None,
        "--trace-location",
        help="Search a Unity Catalog location 'catalog.schema.prefix' ('catalog.schema' searches the historical schema-linked tables).",
    ),
    sql_warehouse_id: str | None = typer.Option(
        None,
        "--sql-warehouse-id",
        help="SQL warehouse for Unity Catalog reads (default: $MLFLOW_TRACING_SQL_WAREHOUSE_ID or project config).",
    ),
):
    """Search and retrieve traces."""
    from claudetracing.client import TracingClient
    from claudetracing.formatters import (
        format_for_context,
        format_tool_usage,
        format_traces_json,
        format_traces_summary,
    )
    from claudetracing.setup import load_tracing_env

    formatters = {
        "summary": format_traces_summary,
        "json": format_traces_json,
        "context": format_for_context,
        "tools": format_tool_usage,
    }
    if format not in formatters:
        raise typer.BadParameter(
            f"Invalid format '{format}'. Choose from: summary, json, context, tools."
        )

    load_tracing_env()
    try:
        client = TracingClient(
            trace_location=trace_location, sql_warehouse_id=sql_warehouse_id
        )
        if trace_id:
            trace = client.get_trace(trace_id)
            if not trace:
                typer.echo(f"Trace not found: {trace_id}", err=True)
                raise typer.Exit(1)
            traces = [trace]
        elif hours or since:
            normalized_since = (
                since[:-1] + "+00:00" if since and since.endswith("Z") else since
            )
            since_dt = (
                datetime.fromisoformat(normalized_since) if normalized_since else None
            )
            traces = client.search_traces_by_time(
                experiment_name=experiment,
                experiment_id=experiment_id,
                hours=hours,
                since=since_dt,
                max_results=limit,
            )
        else:
            traces = client.search_traces(
                experiment_name=experiment,
                experiment_id=experiment_id,
                max_results=limit,
            )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    output = formatters[format](traces)

    typer.echo(output)


@app.command()
def mirror(
    trace_location: str = typer.Option(
        ...,
        "--trace-location",
        help="Destination Unity Catalog location 'catalog.schema.table_prefix' (three parts required).",
    ),
    source_experiment: str | None = typer.Option(
        None, "--source-experiment", help="Source experiment name/path (never created)."
    ),
    source_experiment_id: str | None = typer.Option(
        None, "--source-experiment-id", help="Source experiment ID."
    ),
    from_jsonl: Path | None = typer.Option(
        None,
        "--from-jsonl",
        exists=True,
        dir_okay=False,
        help="JSONL of native Trace.to_json() rows or scratchpad mlflow_export rows.",
    ),
    target_experiment: str | None = typer.Option(
        None,
        "--target-experiment",
        help="Destination experiment to create/link to the trace location (optional).",
    ),
    profile: str | None = typer.Option(
        None, "--profile", "-p", help="Databricks profile of the destination workspace."
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        "-u",
        help="Destination tracking URI (databricks[://profile]).",
    ),
    source_tracking_uri: str | None = typer.Option(
        None,
        "--source-tracking-uri",
        help="Tracking URI of the source (defaults to the destination).",
    ),
    sql_warehouse_id: str | None = typer.Option(
        None,
        "--sql-warehouse-id",
        help="SQL warehouse for provisioning and read-back verification.",
    ),
    rehydrate_missing: bool = typer.Option(
        False,
        "--rehydrate-missing",
        help="Fetch spans missing from a JSONL export from the source workspace by trace ID.",
    ),
    reconstruct_stubs: bool = typer.Option(
        False,
        "--reconstruct-stubs",
        help="Rebuild stub-only JSONL spans as a root + child span tree, marked as reconstructed.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Parse, validate and report without any destination call.",
    ),
    checkpoint: Path | None = typer.Option(
        None,
        "--checkpoint",
        help="SQLite checkpoint for resume (default: $XDG_STATE_HOME/claudetracing/mirror-checkpoint.sqlite).",
    ),
    page_size: int | None = typer.Option(
        None,
        "--page-size",
        min=1,
        help="Traces per source search page (default: MLflow's page size, 100). Never limits the total.",
    ),
    format: str = typer.Option(
        "summary", "-f", "--format", help="Output: summary|json"
    ),
):
    """Mirror historical traces into a Unity Catalog trace location (Zerobus OTLP tables)."""
    from mlflow.exceptions import MlflowException

    from claudetracing.mirror import mirror_traces
    from claudetracing.mirror_writer import MirrorWriteError
    from claudetracing.uc import UcBindingError

    if format not in ("summary", "json"):
        raise typer.BadParameter("Invalid format. Choose from: summary, json.")
    if profile and tracking_uri:
        raise typer.BadParameter("Use --profile or --tracking-uri, not both.")

    try:
        report = mirror_traces(
            trace_location=trace_location,
            source_experiment=source_experiment,
            source_experiment_id=source_experiment_id,
            from_jsonl=from_jsonl,
            target_experiment=target_experiment,
            tracking_uri=f"databricks://{profile}" if profile else tracking_uri,
            source_tracking_uri=source_tracking_uri,
            sql_warehouse_id=sql_warehouse_id,
            rehydrate_missing=rehydrate_missing,
            reconstruct_stubs=reconstruct_stubs,
            dry_run=dry_run,
            checkpoint=checkpoint,
            page_size=page_size,
            progress=lambda msg: typer.echo(msg, err=True),
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    except (UcBindingError, MirrorWriteError, MlflowException) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e

    if format == "json":
        typer.echo(report.model_dump_json(indent=2))
    else:
        mode = "dry run" if report.dry_run else "mirror"
        typer.echo(f"Mirror {mode}: {report.source} -> {report.target}")
        if report.target_experiment_id:
            typer.echo(f"  Target experiment: {report.target_experiment_id}")
        typer.echo(
            f"  Traces: {report.traces_scanned} scanned, {report.traces_valid} valid, "
            f"{report.traces_invalid} invalid, {report.traces_deferred} deferred"
        )
        typer.echo(
            f"  Spans: {report.spans_declared} declared, {report.spans_incomplete} incomplete, "
            f"{report.spans_recovered} recovered, {report.spans_reconstructed} reconstructed, "
            f"{report.spans_uploaded} uploaded"
        )
        typer.echo(
            f"  Written: {report.traces_written}, verified: {report.traces_verified}, "
            f"already present: {report.traces_already_present}, conflicts: {report.conflicts}, "
            f"unconfirmed: {report.unconfirmed}"
        )
        for d in report.diagnostics:
            where = f"line {d.line}" if d.line else (d.source_trace_id or "")
            typer.echo(f"  [{d.kind}] {where}: {d.message}")
    if not report.ok:
        raise typer.Exit(1)


@app.command("list")
def list_experiments():
    """List available experiments."""
    from claudetracing.client import TracingClient
    from claudetracing.setup import load_tracing_env

    load_tracing_env()
    client = TracingClient()
    experiments = client.list_experiments()

    if not experiments:
        typer.echo("No experiments found.")
        return

    typer.echo("Available experiments:")
    for exp in experiments:
        typer.echo(f"  [{exp['id']}] {exp['name']}")


def main():
    app()


if __name__ == "__main__":
    main()
