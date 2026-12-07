# claudetracing

[![PyPI version](https://img.shields.io/pypi/v/claudetracing.svg)](https://pypi.org/project/claudetracing/)
[![Python versions](https://img.shields.io/pypi/pyversions/claudetracing.svg)](https://pypi.org/project/claudetracing/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/CauchyIO/claudetracing/actions/workflows/ci.yml/badge.svg)](https://github.com/CauchyIO/claudetracing/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/CauchyIO/claudetracing/branch/master/graph/badge.svg)](https://codecov.io/gh/CauchyIO/claudetracing)

CLI to set up tracing for Claude Code, Codex, GitHub Copilot, and Antigravity (`agy`): MLflow, Unity Catalog, and the AWOW v2 trace endpoint (which also takes OpenCode, Pi and Gemini CLI).

## Why this exists

MLflow supports tracing coding agents, but each agent uses a different config file, hook format, and environment setup. Some agents accept an experiment name while others (`@mlflow/codex`) require a numeric experiment ID, and putting Databricks profiles or bearer tokens directly into project config files makes them easy to leak into git.

`claudetracing` standardizes that setup across a project and team:

- **One setup for whichever agent you use**: Run `traces init` once in a repo to wire up Claude Code, Codex, Copilot, and Antigravity against the same MLflow experiment (defaulting to `/Workspace/Shared/<repo>` on Databricks). Teammates can switch between agents and still log to the same place.
- **Shared project config, local credentials**: Project-level settings (experiment name/ID, enabled plugins, hooks) are written to files you can commit to the repo, while personal `~/.databrickscfg` profile names and tokens stay in gitignored `.local.json` files. The same committed config also works headlessly in CI with a service principal (`--spn`).
- **No manual wiring**: It creates or looks up the MLflow experiment ID up front, installs the Claude Code plugin, chains into Codex Desktop's notify hook without clobbering it, and updates `.gitignore`.

## Install

```bash
uv add claudetracing
# or: pip install claudetracing
```

## Setup

Run interactively in your repo:

```bash
traces init
```

Or pass flags directly:

```bash
# Databricks (CLI profile from ~/.databrickscfg)
traces init --agent all --profile my-workspace --yes

# Databricks (headless / CI service principal via DATABRICKS_* env vars)
traces init --agent all --spn --yes

# Self-hosted MLflow
traces init --agent all --tracking-uri https://mlflow.example.com --token $MLFLOW_TRACKING_TOKEN --yes

# Local MLflow (http://localhost:5000)
traces init --agent all --tracking-uri http://localhost:5000 --yes
```

`--agent` accepts `all`, `both` (Claude + Codex), `claude`, `codex`, `copilot` (`ghcp`), or `agy` (`antigravity`).
Experiment names default to `/Workspace/Shared/<repo>` on Databricks and `<repo>` elsewhere; override with `-e <name>` or `--experiment-id <id>`.

## Unity Catalog trace tables

On Databricks, traces can be stored in Unity Catalog tables instead of the experiment. Databricks ingests them through its OTLP endpoint (Zerobus Ingest), so no collector or streaming job is needed.

```bash
traces init --agent all --profile my-workspace \
  -e /Workspace/Shared/coding-agents \
  --trace-location observability.agents \
  --sql-warehouse-id $WAREHOUSE_ID --yes
```

- `--trace-location catalog.schema[.table_prefix]`: with two parts, the experiment ID becomes the table prefix. `init` creates or links the experiment to that prefix once, reads the link back, and only then writes every agent's config with the resolved three-part `catalog.schema.prefix`.
- `--sql-warehouse-id`: used for provisioning and reads. Defaults to `$MLFLOW_TRACING_SQL_WAREHOUSE_ID`, then the project config, then a warehouse discovered in the workspace (running ones first).
- The catalog and schema must exist. You need table-create rights on the schema and `CAN USE` on the warehouse.
- An experiment already linked to a different location is reported as a conflict and never relinked. If linking fails, the experiment is kept and a rerun picks up where it stopped.
- Every `init` variant (`traces codex|copilot|agy init`) takes both flags. The Copilot and Antigravity hooks check the experiment's link before each export and export nothing if it no longer matches.

`traces search` reads the configured location automatically. Pass `--trace-location` to search another one; `catalog.schema` searches the older schema-wide tables. `--trace-id` accepts `trace:/catalog.schema.prefix/<hex>`, a raw 32-hex ID (qualified with the selected location), or a legacy `tr-...` ID.

### Mirroring historical traces

`traces mirror` copies existing traces into a UC location. It keeps their OTel trace and span IDs, timings, tags (`mlflow.user`, git, files, tokens), and session metadata, and records the source trace ID as `claudetracing.mirror.*` metadata.

```bash
# From a live experiment into a new destination experiment
traces mirror --profile my-workspace \
  --source-experiment /Workspace/Shared/linear \
  --target-experiment /Workspace/Shared/linear-uc \
  --trace-location observability.agents.linear --sql-warehouse-id $WAREHOUSE_ID

# Check an export offline (no Databricks calls)
traces mirror --from-jsonl traces.jsonl --trace-location observability.agents.linear --dry-run -f json
```

- Sources: `--source-experiment`, `--source-experiment-id`, or `--from-jsonl` (pick exactly one). `--from-jsonl` reads native `Trace.to_json()` rows or `mlflow_export` rows (`info`, `request`, `response`, `spans`).
- Every source row is validated before anything is written. Exports whose spans are serialization stubs are rejected unless you pass `--rehydrate-missing` (fetch the original spans by trace ID, from `--source-tracking-uri`) or `--reconstruct-stubs` (rebuild a root plus child span tree from span IDs and names, marked `claudetracing.mirror.reconstructed`).
- Each trace is read back and compared span by span before it counts as verified. Progress is checkpointed in SQLite (`--checkpoint`, default `$XDG_STATE_HOME/claudetracing/`), so a rerun skips verified traces.
- Exit codes: `0` if every trace is verified or was already present (traces still in progress are deferred to a later run), `1` for invalid rows, conflicts, or unconfirmed writes (the report is still printed), `2` for bad arguments.

## AWOW v2 trace endpoint

`--endpoint` ships complete session transcripts to an AWOW v2 trace ingest endpoint. You can use it alone or alongside the MLflow and Unity Catalog flags above.

```bash
# AWOW only (no MLflow server is assumed)
traces init --agent all --endpoint https://traces.example:8444/api/v2/traces --endpoint-token $AWOW_TOKEN --yes

# AWOW alongside a Unity Catalog location
traces init --agent all --profile my-workspace --trace-location observability.agents \
  --endpoint https://traces.example:8444/api/v2/traces --yes
```

- **Hooks**: Claude Code (`Stop`/`SubagentStop` in the background, `SessionEnd` in line so headless `claude -p` lands its tail), Copilot, and Antigravity run `traces ship-hook`. OpenCode, Pi and Gemini CLI have no hook here; `traces ship` sweeps their stores.
- **Codex hooks**: `traces init` adds `SessionStart`, `Stop`, `SubagentStop` and `SessionEnd` handlers to `$CODEX_HOME/hooks.json`. Each runs `ship-hook codex --detach` with Codex's JSON on stdin. They detach because Codex gives `SessionEnd` at most 3 seconds. `SubagentStop` ships the parent rollout first and then the child that `agent_transcript_path` names. A `hooks.json` hook is user-level: it fires in every project and does nothing where no `.claudetracing/endpoint.json` sits at or above the working directory. Codex runs a hook only after you approve it in `/hooks`. `traces status` and `traces init` show which claudetracing hooks are trusted, untrusted or modified. claudetracing never approves them itself. Until you approve them, the legacy `notify` (`traces codex-notify`) still ships each finished turn and hands it to `mlflow-codex`. Both triggers ship the same streams under one lock.
- **What ships**: every record of the local transcript, including subagent transcripts linked to the call that spawned them, and the full text of spilled tool output (Claude Code `tool-results/`, Antigravity `steps/<n>/output.txt`, OpenCode `tool-output/`, Pi's bash logs). A spill file is read only from its harness's own spill folder and never through a symlink.
- **Codex subagents**: every ship looks up a thread's children in Codex's thread index (`state_5.sqlite` under `sqlite_home` / `$CODEX_SQLITE_HOME` / `$CODEX_HOME`). That covers spawned threads (`thread_spawn_edges`) and guardian reviewer threads, which only their own `session_meta.parent_thread_id` links to the parent. A child that keeps running after its parent's spawn record shipped is still followed.
- **Provenance**: every session registers with `cwd`, `repo_url` (credentials stripped), `git_branch` and `git_sha`. Codex records these at session start, and Claude Code records the branch. Missing values come from git as it was when the session started: the HEAD reflog entry at `started_at`, not today's HEAD. If the reflog does not reach back that far, the commit is left unset. Antigravity's working directory comes from its `history.jsonl`.
- **Claude Code accounts**: sweeps read `$CLAUDE_CONFIG_DIR`, `~/.claude`, `~/.claude-<account>` and `~/.claude-accounts/<account>`.
- **Before anything leaves the machine**: credentials are removed with the `uc_traces` scrubbers, line by line, and private-key blocks are removed whole. Payloads over 2 KiB are zstd-compressed and stored in the BlobStore before the step that references them.
- **Durability**: every batch is written to a local journal (`$XDG_STATE_HOME/claudetracing/awow-journal.sqlite`) before it is sent, under an `operation_id`. A run that dies replays the same batch next time. `traces ship` also checks each stream against the endpoint and re-ships any tail the endpoint lost. A record that cannot be read halts its stream; `traces status` shows it, and the record is not skipped.
- **Headless**: set `AWOW_TRACES_ENDPOINT` and `AWOW_TRACES_TOKEN`. A launcher can link the sessions it starts with `AWOW_PARENT_TRACE_ID` (and `AWOW_PARENT_STEP_SEQ`, `AWOW_ROOT_TRACE_ID`). `AWOW_TRACES_HTTP_TIMEOUT` caps each HTTP call in seconds; there is no client timeout by default.

```bash
traces ship                          # Sweep this project's sessions (all configured agents)
traces ship --agent pi               # Sweep one agent
traces ship --agent codex --path <parent.jsonl> --path <child.jsonl> --seal
traces atif --agent opencode ses_<id>  # Print a session as an ATIF v1.8 trajectory (also pi, gemini)
```

The wire contract is in [docs/adr/001-awow-v2-endpoint.md](docs/adr/001-awow-v2-endpoint.md).

## Commands

```bash
traces init                         # Configure tracing
traces codex init                   # Configure Codex only
traces copilot init                 # Configure Copilot only
traces agy init                     # Configure Antigravity only
traces status                       # Show config status per agent
traces disable                      # Remove tracing config from the repo

traces list                         # List experiments
traces search                       # Recent traces for this project
traces search --hours 24 -l 20      # Last 24h, limit 20
traces search --since 2026-10-01    # Since ISO date/timestamp
traces search --trace-id <id>       # Single trace by ID
traces search --trace-location c.s.p  # Search a Unity Catalog location
traces search -f [summary|json|context|tools]

traces mirror --trace-location c.s.p --from-jsonl <file>  # Copy traces into UC

traces ship                         # Ship sessions to the AWOW endpoint
traces atif --agent pi <file>       # Session as ATIF v1.8
```

## What gets written

| Agent | Committed | Gitignored | Notes |
| :--- | :--- | :--- | :--- |
| Claude Code | `.claude/settings.json` | `.claude/settings.local.json` | Installs `mlflow-tracing@mlflow-plugins` |
| Codex | `.codex/config.toml` | `.codex/mlflow-tracing.json` | Requires `npm i -g @mlflow/codex` |
| Copilot | `.github/hooks/mlflow-tracing.json` | `.github/hooks/mlflow-tracing.local.json` | Runs `traces copilot-hook` on stop |
| Antigravity | `.agents/hooks.json` | `.agents/mlflow-tracing.json` | Runs `traces agy-hook` on stop |
| AWOW endpoint | `.claudetracing/endpoint.json` plus the hooks above | `.claudetracing/endpoint.local.json` | Token only in the local file; Codex hooks go to the user-level `$CODEX_HOME/hooks.json` |

## Releasing

Bump the version in `pyproject.toml` and add a `## v<version>` section to `CHANGELOG.md`:

```bash
uv version --bump patch   # or minor / major
```

Merging to `master` builds the package, publishes to PyPI, tags `v<version>`, and creates the GitHub release from `CHANGELOG.md`.

## License

MIT
