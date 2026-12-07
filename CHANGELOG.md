# Changelog

What each claudetracing release changed, newest first. The pull request that bumps the version in `pyproject.toml` (`uv version --bump patch|minor|major`) adds its section here. When the bump lands on `master`, CI publishes the package to PyPI and creates the GitHub release with that section as its body.

## v0.8.0

- New `--endpoint` (and `--endpoint-token`) on `traces init` and `traces codex|copilot|agy init` ships complete transcripts to an AWOW v2 trace endpoint. You can use it alone or beside MLflow / Unity Catalog. One committed `.claudetracing/endpoint.json` plus a gitignored token file; hooks for Claude Code, Codex, Copilot and Antigravity.
- New `traces ship` sweeps a project's sessions. It replays batches whose receipt never arrived (same `operation_id`) and re-ships any tail the endpoint lost. A durable SQLite journal holds a byte cursor for JSONL transcripts and a snapshot watermark for OpenCode SQLite and Gemini CLI documents.
- Credentials are scrubbed client-side with the `uc_traces` scrubbers before hashing or upload. Payloads over 2 KiB go zstd-compressed to the BlobStore before the step that references them; batches stay under the 4 MiB envelope cap.
- Spilled tool output is shipped in full, read only from each harness's own spill folder: Claude Code `tool-results/`, Antigravity `steps/<n>/output.txt`, OpenCode `tool-output/`, Pi's bash logs. Subagents are linked to the call that spawned them: Claude Code `subagents/`, Codex `spawn_agent` threads, Antigravity `invoke_subagent`, OpenCode `task` sessions, and Copilot `parentToolCallId`.
- ATIF v1.8 adapters for OpenCode, Pi and Gemini CLI follow Harbor's mapping. `traces atif` prints a validated trajectory. Pi keeps every branch of its session tree.
- `traces codex|copilot|agy init` now share one option set with `traces init`.
- Codex (checked against cli 0.174.0): `--endpoint` adds `SessionStart`, `Stop`, `SubagentStop` and `SessionEnd` hooks to `$CODEX_HOME/hooks.json`. They run beside the legacy `notify`, and `ship-hook codex` reads their stdin payloads. `traces status` reports whether Codex trusts each hook; you approve them in `/hooks`. A child keeps shipping after its parent's spawn record has shipped, and guardian reviewer threads ship under the thread they reviewed.
- Every session registers `cwd`, `repo_url`, `git_branch` and `git_sha`. Values the harness did not record are read from git as it stood when the session started. Antigravity's working directory comes from its prompt history, and sweeps read every Claude Code account root (`$CLAUDE_CONFIG_DIR`, `~/.claude`, `~/.claude-<account>`, `~/.claude-accounts/<account>`).
- Adds `zstandard` as a direct dependency.

## v0.7.0

- Unity Catalog trace tables for all four agents: `traces init` and `traces codex|copilot|agy init` take `--trace-location catalog.schema[.prefix]` and `--sql-warehouse-id`. The experiment is linked once and verified, then every agent gets the resolved three-part prefix and warehouse.
- `traces status` shows each agent's trace location and SQL warehouse. `traces disable` removes them.
- The Copilot and Antigravity hooks check the experiment's UC link before exporting, and each hook reads only its own agent's config.
- `traces search` reads UC locations (`--trace-location`, `--sql-warehouse-id`, or the project config) and accepts `trace:/...` and raw 32-hex trace IDs. Results now include trace metadata, location, and client request ID.
- New `traces mirror` command copies historical traces from an experiment or a JSONL export into a UC location: validate first, write through the Databricks trace-info and OTLP endpoints, read back to verify, and resume from a checkpoint. Stub-only exports can be rehydrated from the source (`--rehydrate-missing`) or rebuilt (`--reconstruct-stubs`).
- Requires `mlflow>=3.17.1`, the version the UC binding and OTLP contracts were checked against.

## v0.6.1

- Depend on `mlflow>=3.14` instead of `mlflow[databricks]>=3.14`. The `databricks` extra pulled in `databricks-agents` and, through it, `whenever`, which has no Python 3.14 wheels, so `uv tool install claudetracing` failed on 3.14 machines without a Rust compiler. claudetracing uses none of the extra's packages; Databricks authentication comes from `databricks-sdk`, which `mlflow` already requires.
- List Python 3.13 and 3.14 as supported; the test suite passes on 3.10 through 3.14.

## v0.6.0

- Support Claude Code, Codex, GitHub Copilot (`copilot`), and Antigravity (`agy`) via `traces init --agent [all|both|claude|codex|copilot|agy]`.
- Support local (`http://localhost:5000`) and self-hosted (`--tracking-uri` + `--token`) MLflow servers in addition to Databricks profiles (`--profile`) and service principals (`--spn`).
- Switch Claude Code setup to MLflow 3.14's `mlflow-tracing@mlflow-plugins` plugin and native `"env"` block in `.claude/settings.json`, removing the old Python Stop hook and custom git/token/model enrichment wrappers.
- Switch Codex setup to `@mlflow/codex` (`mlflow-codex notify-hook`) via `.codex/config.toml` and `.codex/mlflow-tracing.json`, replacing `traces codex replay` from v0.5.0.
- Add `traces copilot-hook` and `traces agy-hook` to convert Copilot and Antigravity session transcripts into MLflow traces.
- Release on merge: pushing a new version in `pyproject.toml` to `master` publishes to PyPI, tags `v<version>`, and creates the GitHub release from `CHANGELOG.md`.

## v0.5.0

- Native Codex conversation tracing: `traces codex init` registers tracing per project and `traces codex replay` backfills completed turns into session-grouped MLflow traces with tool calls, timings, model tags and token deltas. The full rollout is archived with a checksum (`--no-archive` opts out). (#5)

## v0.4.0

- `model` enrichment: traces carry `model` and `model.primary` tags recording the serving model(s) of the session. (#4)

## v0.3.0

- Databricks auth resolved from the environment: the Stop hook loads the project's `environment` block (`settings.json`, then `settings.local.json`; existing environment wins) before any MLflow call, so a bare `databricks` tracking URI works on a laptop with the profile in `.local` and headless with a service principal. (#3)
- `traces init --spn` for headless service-principal setup. (#3)

## v0.2.0

- Trace enrichment system: `git`, `files` and `tokens` enrichments attached as trace tags, configured per project through `CLAUDETRACING_ENRICHMENTS`. (#2)

## v0.1.3

- Fix the CLI hanging on start by removing eager MLflow imports from the package init.
- Tag-based PyPI release workflow. (#1)

## v0.1.0

- Initial release: the `traces` CLI wires the MLflow Claude Code Stop hook into a project against a Databricks workspace.
