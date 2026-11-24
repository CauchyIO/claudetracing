"""CLI entry point for Claude Code, Codex, Copilot, and Antigravity (agy) MLflow tracing."""

from datetime import datetime
from pathlib import Path
from typing import cast

import typer

from claudetracing import __version__

app = typer.Typer(
    help="Standardized MLflow tracing setup and CLI for Claude Code, Codex, GitHub Copilot, and Antigravity (agy)"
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


@app.command()
def init(
    agent: str | None = typer.Option(
        None,
        "--agent",
        "-a",
        help="Agent(s) to configure: 'all', 'both', 'claude', 'codex', 'copilot', or 'agy' (prompted if omitted).",
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        "-u",
        help="MLflow tracking URI (e.g., 'databricks', 'http://localhost:5000', 'https://mlflow.example.com').",
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        "-p",
        help="Databricks CLI/OAuth profile from ~/.databrickscfg.",
    ),
    spn: bool = typer.Option(
        False,
        "--spn",
        help="Configure headless service-principal auth (credentials come from DATABRICKS_HOST/CLIENT_ID/CLIENT_SECRET).",
    ),
    experiment: str | None = typer.Option(
        None,
        "--experiment",
        "-e",
        help="MLflow experiment name or Databricks workspace path.",
    ),
    experiment_id: str | None = typer.Option(
        None,
        "--experiment-id",
        help="Explicit MLflow experiment ID.",
    ),
    token: str | None = typer.Option(
        None,
        "--token",
        help="Bearer token (MLFLOW_TRACKING_TOKEN) for a self-hosted MLflow server.",
    ),
    trace_location: str | None = typer.Option(
        None,
        "--trace-location",
        help="Unity Catalog trace location 'catalog.schema[.table_prefix]'. Two parts use the experiment ID as the prefix.",
    ),
    sql_warehouse_id: str | None = typer.Option(
        None,
        "--sql-warehouse-id",
        help="SQL warehouse for Unity Catalog provisioning and reads (default: $MLFLOW_TRACING_SQL_WAREHOUSE_ID, project config, or auto-discovered).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip interactive prompts and use supplied flags or defaults.",
    ),
):
    """Initialize MLflow tracing for coding agents in the current project."""
    from claudetracing.setup import VALID_AGENTS, AgentChoice, run_setup

    normalized_agent = agent
    if normalized_agent == "ghcp":
        normalized_agent = "copilot"
    elif normalized_agent == "antigravity":
        normalized_agent = "agy"

    if normalized_agent is not None and normalized_agent not in VALID_AGENTS:
        raise typer.BadParameter(
            f"Invalid --agent value. Choose from: {', '.join(VALID_AGENTS)}"
        )

    raise SystemExit(
        run_setup(
            spn=spn,
            agent=cast(AgentChoice | None, normalized_agent),
            tracking_uri=tracking_uri,
            profile=profile,
            experiment=experiment,
            experiment_id=experiment_id,
            tracking_token=token,
            trace_location=trace_location,
            sql_warehouse_id=sql_warehouse_id,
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
) -> None:
    from claudetracing.setup import LOCAL_DEFAULT_URI, AgentChoice, run_setup

    if profile and tracking_uri:
        raise typer.BadParameter("Use --profile or --tracking-uri, not both")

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
            yes=yes,
        )
    )


@codex_app.command("init")
def codex_init(
    experiment: str | None = typer.Option(
        None, "--experiment", "-e", help="MLflow experiment name/path"
    ),
    experiment_id: str | None = typer.Option(
        None, "--experiment-id", help="Explicit MLflow experiment ID"
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        "-u",
        help="MLflow tracking URI (defaults to http://localhost:5000)",
    ),
    profile: str | None = typer.Option(
        None, "--profile", "-p", help="Databricks OAuth/CLI profile"
    ),
    trace_location: str | None = typer.Option(
        None,
        "--trace-location",
        help="Unity Catalog trace location 'catalog.schema[.table_prefix]'. Two parts use the experiment ID as the prefix.",
    ),
    sql_warehouse_id: str | None = typer.Option(
        None,
        "--sql-warehouse-id",
        help="SQL warehouse for Unity Catalog provisioning and reads (default: $MLFLOW_TRACING_SQL_WAREHOUSE_ID, project config, or auto-discovered).",
    ),
    token: str | None = typer.Option(
        None, "--token", help="Bearer token (MLFLOW_TRACKING_TOKEN)"
    ),
    spn: bool = typer.Option(
        False, "--spn", help="Configure headless service-principal auth"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip interactive confirmation"
    ),
):
    """Configure Codex CLI tracing (.codex/config.toml and .codex/mlflow-tracing.json)."""
    _single_agent_init(
        "codex",
        "Codex",
        "./.codex/",
        experiment,
        experiment_id,
        tracking_uri,
        profile,
        trace_location,
        yes,
        token=token,
        spn=spn,
        sql_warehouse_id=sql_warehouse_id,
    )


@copilot_app.command("init")
def copilot_init(
    experiment: str | None = typer.Option(
        None, "--experiment", "-e", help="MLflow experiment name/path"
    ),
    experiment_id: str | None = typer.Option(
        None, "--experiment-id", help="Explicit MLflow experiment ID"
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        "-u",
        help="MLflow tracking URI (defaults to http://localhost:5000)",
    ),
    profile: str | None = typer.Option(
        None, "--profile", "-p", help="Databricks OAuth/CLI profile"
    ),
    trace_location: str | None = typer.Option(
        None,
        "--trace-location",
        help="Unity Catalog trace location 'catalog.schema[.table_prefix]'. Two parts use the experiment ID as the prefix.",
    ),
    sql_warehouse_id: str | None = typer.Option(
        None,
        "--sql-warehouse-id",
        help="SQL warehouse for Unity Catalog provisioning and reads (default: $MLFLOW_TRACING_SQL_WAREHOUSE_ID, project config, or auto-discovered).",
    ),
    token: str | None = typer.Option(
        None, "--token", help="Bearer token (MLFLOW_TRACKING_TOKEN)"
    ),
    spn: bool = typer.Option(
        False, "--spn", help="Configure headless service-principal auth"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip interactive confirmation"
    ),
):
    """Configure GitHub Copilot tracing (.github/hooks/mlflow-tracing.json)."""
    _single_agent_init(
        "copilot",
        "GitHub Copilot",
        "./.github/hooks/",
        experiment,
        experiment_id,
        tracking_uri,
        profile,
        trace_location,
        yes,
        token=token,
        spn=spn,
        sql_warehouse_id=sql_warehouse_id,
    )


@agy_app.command("init")
def agy_init(
    experiment: str | None = typer.Option(
        None, "--experiment", "-e", help="MLflow experiment name/path"
    ),
    experiment_id: str | None = typer.Option(
        None, "--experiment-id", help="Explicit MLflow experiment ID"
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        "-u",
        help="MLflow tracking URI (defaults to http://localhost:5000)",
    ),
    profile: str | None = typer.Option(
        None, "--profile", "-p", help="Databricks OAuth/CLI profile"
    ),
    trace_location: str | None = typer.Option(
        None,
        "--trace-location",
        help="Unity Catalog trace location 'catalog.schema[.table_prefix]'. Two parts use the experiment ID as the prefix.",
    ),
    sql_warehouse_id: str | None = typer.Option(
        None,
        "--sql-warehouse-id",
        help="SQL warehouse for Unity Catalog provisioning and reads (default: $MLFLOW_TRACING_SQL_WAREHOUSE_ID, project config, or auto-discovered).",
    ),
    token: str | None = typer.Option(
        None, "--token", help="Bearer token (MLFLOW_TRACKING_TOKEN)"
    ),
    spn: bool = typer.Option(
        False, "--spn", help="Configure headless service-principal auth"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip interactive confirmation"
    ),
):
    """Configure Google Antigravity (agy) tracing (.agents/hooks.json and .agents/mlflow-tracing.json)."""
    _single_agent_init(
        "agy",
        "Antigravity (agy)",
        "./.agents/",
        experiment,
        experiment_id,
        tracking_uri,
        profile,
        trace_location,
        yes,
        token=token,
        spn=spn,
        sql_warehouse_id=sql_warehouse_id,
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
