"""Tests for Claude Code and unified MLflow tracing setup."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from claudetracing.setup import (
    create_settings_file,
    disable_project_tracing,
    get_databricks_profiles,
    get_project_status,
    is_valid_tracking_uri,
    load_tracing_env,
    resolve_experiment,
    run_setup,
    update_gitignore,
)


def test_creates_settings_for_databricks_profile(tmp_path: Path):
    """Databricks profile setup writes bare URI to settings.json and profile URI to settings.local.json."""
    settings_path = create_settings_file(
        profile="my-profile",
        experiment_path="/Workspace/Shared/test-experiment",
        project_root=tmp_path,
        experiment_id="12345",
    )

    assert settings_path == tmp_path / ".claude" / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))

    assert settings["env"]["MLFLOW_CLAUDE_TRACING_ENABLED"] == "true"
    assert settings["env"]["MLFLOW_TRACKING_URI"] == "databricks"
    assert (
        settings["env"]["MLFLOW_EXPERIMENT_NAME"] == "/Workspace/Shared/test-experiment"
    )
    assert settings["env"]["MLFLOW_EXPERIMENT_ID"] == "12345"
    assert "DATABRICKS_CONFIG_PROFILE" not in settings["env"]
    assert "environment" not in settings

    local = json.loads(
        (tmp_path / ".claude" / "settings.local.json").read_text(encoding="utf-8")
    )
    assert local["env"]["MLFLOW_TRACKING_URI"] == "databricks://my-profile"
    assert local["env"]["DATABRICKS_CONFIG_PROFILE"] == "my-profile"


def test_creates_settings_for_self_hosted_mlflow(tmp_path: Path):
    """Self-hosted MLflow stores tracking URI in settings.json and bearer token in settings.local.json."""
    settings_path = create_settings_file(
        profile=None,
        experiment_path="my-team-project",
        project_root=tmp_path,
        tracking_uri="https://mlflow.internal.example.com",
        experiment_id="42",
        tracking_token="secret-bearer-token",
    )

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert (
        settings["env"]["MLFLOW_TRACKING_URI"] == "https://mlflow.internal.example.com"
    )
    assert settings["env"]["MLFLOW_EXPERIMENT_NAME"] == "my-team-project"
    assert settings["env"]["MLFLOW_EXPERIMENT_ID"] == "42"
    assert "MLFLOW_TRACKING_TOKEN" not in settings["env"]

    local = json.loads(
        (tmp_path / ".claude" / "settings.local.json").read_text(encoding="utf-8")
    )
    assert local["env"]["MLFLOW_TRACKING_TOKEN"] == "secret-bearer-token"


def test_spn_mode_commits_bare_uri_without_local_file(tmp_path: Path):
    """spn=True commits a bare databricks URI and writes no settings.local.json."""
    create_settings_file(
        profile=None,
        experiment_path="/Workspace/Shared/spn-exp",
        project_root=tmp_path,
        spn=True,
    )

    settings = json.loads(
        (tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    assert settings["env"]["MLFLOW_TRACKING_URI"] == "databricks"
    assert "DATABRICKS_CONFIG_PROFILE" not in settings["env"]
    assert not (tmp_path / ".claude" / "settings.local.json").exists()


def test_migrates_legacy_environment_and_cleans_retired_python_hooks(tmp_path: Path):
    """Legacy 'environment' block and retired Python Stop hooks are migrated/removed while preserving user config."""
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    existing = {
        "hooks": {
            "Stop": [
                {
                    "hooks": [
                        {"type": "command", "command": "echo 'custom stop hook'"},
                        {
                            "type": "command",
                            "command": 'uv run python -c "from claudetracing.hooks import enriched_stop_hook_handler; enriched_stop_hook_handler()"',
                        },
                    ]
                }
            ],
            "PreToolUse": [{"hooks": [{"type": "command", "command": "echo 'pre'"}]}],
        },
        "environment": {
            "CUSTOM_VAR": "preserve-me",
            "MLFLOW_TRACKING_URI": "databricks://old-profile",
            "DATABRICKS_CONFIG_PROFILE": "old-profile",
            "CLAUDETRACING_ENRICHMENTS": "git,tokens",
        },
    }
    settings_path = claude_dir / "settings.json"
    settings_path.write_text(json.dumps(existing), encoding="utf-8")

    create_settings_file(
        profile="new-profile",
        experiment_path="/Workspace/Shared/new",
        project_root=tmp_path,
    )

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "environment" not in settings
    assert settings["env"]["CUSTOM_VAR"] == "preserve-me"
    assert settings["env"]["MLFLOW_TRACKING_URI"] == "databricks"
    assert "DATABRICKS_CONFIG_PROFILE" not in settings["env"]
    assert "CLAUDETRACING_ENRICHMENTS" not in settings["env"]

    assert "PreToolUse" in settings["hooks"]
    stop_hooks = settings["hooks"]["Stop"][0]["hooks"]
    assert len(stop_hooks) == 1
    assert stop_hooks[0]["command"] == "echo 'custom stop hook'"


def test_load_tracing_env_precedence(tmp_path: Path, monkeypatch):
    """Precedence: os.environ > settings.local.json > settings.json > .codex/mlflow-tracing.json."""
    for key in list(os.environ):
        if key.startswith(("MLFLOW_", "DATABRICKS_", "CT_TEST_")):
            monkeypatch.delenv(key, raising=False)

    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir()
    (codex_dir / "mlflow-tracing.json").write_text(
        json.dumps({"trackingUri": "http://from-codex:5000", "experimentId": "99"}),
        encoding="utf-8",
    )

    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.json").write_text(
        json.dumps(
            {
                "env": {
                    "MLFLOW_TRACKING_URI": "http://from-settings:5000",
                    "CT_TEST_OVERRIDE": "from_settings",
                    "CT_TEST_EXISTING": "from_settings",
                }
            }
        ),
        encoding="utf-8",
    )
    (claude_dir / "settings.local.json").write_text(
        json.dumps({"env": {"CT_TEST_OVERRIDE": "from_local"}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CT_TEST_EXISTING", "from_real_env")
    load_tracing_env(project_root=tmp_path)

    assert os.environ["MLFLOW_EXPERIMENT_ID"] == "99"  # from .codex fallback
    assert (
        os.environ["MLFLOW_TRACKING_URI"] == "http://from-settings:5000"
    )  # settings.json beats codex
    assert (
        os.environ["CT_TEST_OVERRIDE"] == "from_local"
    )  # settings.local.json beats settings.json
    assert os.environ["CT_TEST_EXISTING"] == "from_real_env"  # real env beats all


def test_resolve_experiment_creates_and_reuses_experiment(tmp_path: Path):
    """resolve_experiment creates a missing experiment and returns its existing ID on subsequent calls."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    ok1, exp_id1 = resolve_experiment(uri, "my-test-exp")
    assert ok1 is True
    assert exp_id1 is not None

    ok2, exp_id2 = resolve_experiment(uri, "my-test-exp")
    assert ok2 is True
    assert exp_id2 == exp_id1


def test_run_setup_non_interactive_configures_both_agents_and_disable(
    tmp_path: Path, monkeypatch
):
    """Non-interactive setup configures both Claude Code and Codex, reports status, and disables cleanly."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user_codex"))

    with patch("claudetracing.setup.resolve_experiment", return_value=(True, "7")):
        rc = run_setup(
            agent="both",
            tracking_uri="https://mlflow.example.com",
            experiment="team-exp",
            tracking_token="tok-123",
            yes=True,
        )
    assert rc == 0

    claude_st, codex_st = get_project_status(tmp_path)
    assert claude_st["enabled"] is True
    assert claude_st["tracking_uri"] == "https://mlflow.example.com"
    assert claude_st["experiment_name"] == "team-exp"
    assert claude_st["experiment_id"] == "7"

    assert codex_st.enabled is True
    assert codex_st.tracking_uri == "https://mlflow.example.com"
    assert codex_st.experiment_id == "7"
    assert codex_st.scope == "project"

    claude_removed, codex_removed = disable_project_tracing(tmp_path)
    assert claude_removed is True
    assert codex_removed is True

    claude_st_after, codex_st_after = get_project_status(tmp_path)
    assert claude_st_after["enabled"] is False
    assert codex_st_after.enabled is False


def test_run_setup_all_agents_and_disable_all(tmp_path: Path, monkeypatch):
    """Non-interactive setup with agent='all' configures Claude, Codex, Copilot, and AGY."""
    from claudetracing.setup import disable_all_project_tracing, get_all_agent_statuses

    monkeypatch.chdir(tmp_path)
    with patch("claudetracing.setup.resolve_experiment", return_value=(True, "9")):
        rc = run_setup(
            agent="all",
            tracking_uri="http://localhost:5000",
            experiment="all-agents-exp",
            yes=True,
        )
    assert rc == 0

    claude_st, codex_st, copilot_st, agy_st = get_all_agent_statuses(tmp_path)
    assert claude_st["enabled"] is True
    assert codex_st.enabled is True
    assert copilot_st.enabled is True
    assert agy_st.enabled is True

    settings = json.loads(
        (tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    assert settings["enabledPlugins"]["mlflow-tracing@mlflow-plugins"] is True

    removed = disable_all_project_tracing(tmp_path)
    assert removed == {
        "claude": True,
        "codex": True,
        "copilot": True,
        "agy": True,
        "awow": False,
    }


def test_gitignore_updated_and_idempotent(tmp_path: Path):
    """update_gitignore adds Claude, Codex, Copilot, and AGY entries once and does not duplicate."""
    gitignore_path = tmp_path / ".gitignore"
    gitignore_path.write_text("*.pyc\n", encoding="utf-8")

    assert update_gitignore(tmp_path, yes=True) is True
    content = gitignore_path.read_text(encoding="utf-8")
    assert ".claude/settings.local.json" in content
    assert ".codex/mlflow-tracing.json" in content
    assert ".github/hooks/mlflow-tracing.local.json" in content
    assert ".agents/mlflow-tracing.json" in content
    assert "mlruns/" in content

    assert update_gitignore(tmp_path, yes=True) is False


def test_is_valid_tracking_uri():
    assert is_valid_tracking_uri("databricks") is True
    assert is_valid_tracking_uri("databricks://my-profile") is True
    assert is_valid_tracking_uri("http://localhost:5000") is True
    assert is_valid_tracking_uri("https://mlflow.example.com") is True
    assert is_valid_tracking_uri("localhost:5000") is False
    assert is_valid_tracking_uri("ftp://example.com") is False


def test_load_tracing_env_upgrades_bare_databricks_from_local_config(
    tmp_path: Path, monkeypatch
):
    """When os.environ has bare 'databricks' and local config has 'databricks://my-prof',
    load_tracing_env() upgrades to the profile URI and sets DATABRICKS_CONFIG_PROFILE."""
    for key in list(os.environ):
        if key.startswith(("MLFLOW_", "DATABRICKS_")):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")

    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.json").write_text(
        json.dumps({"env": {"MLFLOW_TRACKING_URI": "databricks"}}),
        encoding="utf-8",
    )

    hooks_dir = tmp_path / ".github" / "hooks"
    hooks_dir.mkdir(parents=True)
    (hooks_dir / "mlflow-tracing.local.json").write_text(
        json.dumps({"env": {"MLFLOW_TRACKING_URI": "databricks://my-prof"}}),
        encoding="utf-8",
    )

    load_tracing_env(project_root=tmp_path)

    assert os.environ["MLFLOW_TRACKING_URI"] == "databricks://my-prof"
    assert os.environ["DATABRICKS_CONFIG_PROFILE"] == "my-prof"


def test_create_settings_file_removes_stale_profile_and_extracts_url_prof(
    tmp_path: Path,
):
    """Reconfiguring from profile to spn removes stale DATABRICKS_CONFIG_PROFILE;
    passing tracking_uri='databricks://url-prof' extracts profile into local settings."""
    create_settings_file(
        profile="old-prof",
        experiment_path="/Workspace/Shared/exp",
        project_root=tmp_path,
        experiment_id="1",
    )
    local_before = json.loads(
        (tmp_path / ".claude" / "settings.local.json").read_text(encoding="utf-8")
    )
    assert local_before["env"]["DATABRICKS_CONFIG_PROFILE"] == "old-prof"

    create_settings_file(
        profile=None,
        experiment_path="/Workspace/Shared/exp",
        project_root=tmp_path,
        spn=True,
    )
    settings_after = json.loads(
        (tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    assert "DATABRICKS_CONFIG_PROFILE" not in settings_after["env"]
    assert not (tmp_path / ".claude" / "settings.local.json").exists()

    create_settings_file(
        profile=None,
        experiment_path="/Workspace/Shared/exp",
        project_root=tmp_path,
        tracking_uri="databricks://url-prof",
    )
    local_extracted = json.loads(
        (tmp_path / ".claude" / "settings.local.json").read_text(encoding="utf-8")
    )
    assert local_extracted["env"]["MLFLOW_TRACKING_URI"] == "databricks://url-prof"
    assert local_extracted["env"]["DATABRICKS_CONFIG_PROFILE"] == "url-prof"

    committed = json.loads(
        (tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    assert committed["env"]["MLFLOW_TRACKING_URI"] == "databricks"
    assert "DATABRICKS_CONFIG_PROFILE" not in committed["env"]


def test_get_databricks_profiles(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert get_databricks_profiles() == []

    cfg = tmp_path / ".databrickscfg"
    cfg.write_text(
        "[DEFAULT]\nhost = https://dbc-1.cloud.databricks.com\n\n[work]\nhost = https://dbc-2.cloud.databricks.com\n",
        encoding="utf-8",
    )
    profiles = get_databricks_profiles()
    assert profiles == [
        {"name": "DEFAULT", "host": "https://dbc-1.cloud.databricks.com"},
        {"name": "work", "host": "https://dbc-2.cloud.databricks.com"},
    ]


def test_uc_init_binds_once_and_configures_all_four_agents(
    tmp_path: Path, monkeypatch, fake_databricks
):
    """One verified UC binding is distributed (three-part prefix + warehouse) to every agent."""
    from typer.testing import CliRunner

    from claudetracing.cli import app
    from claudetracing.setup import disable_all_project_tracing, get_all_agent_statuses

    monkeypatch.chdir(tmp_path)
    rc = run_setup(
        agent="all",
        profile="work",
        trace_location="main.agents",
        sql_warehouse_id="wh-running",
        yes=True,
    )
    assert rc == 0
    (exp_id,) = fake_databricks.experiments
    prefix = f"main.agents.{exp_id}"
    assert fake_databricks.link_requests == [exp_id]

    claude_env = json.loads((tmp_path / ".claude" / "settings.json").read_text())["env"]
    assert claude_env["MLFLOW_TRACE_LOCATION"] == prefix
    assert claude_env["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] == "wh-running"
    assert claude_env["MLFLOW_EXPERIMENT_ID"] == exp_id
    codex_cfg = json.loads((tmp_path / ".codex" / "mlflow-tracing.json").read_text())
    assert codex_cfg == {
        "trackingUri": "databricks://work",
        "experimentId": exp_id,
        "traceLocation": prefix,
        "sqlWarehouseId": "wh-running",
    }

    claude_st, codex_st, copilot_st, agy_st = get_all_agent_statuses(tmp_path)
    assert claude_st["trace_location"] == prefix
    for st in (codex_st, copilot_st, agy_st):
        assert (st.trace_location, st.sql_warehouse_id) == (prefix, "wh-running")

    out = CliRunner().invoke(app, ["status"]).stdout
    assert out.count(f"Trace location: {prefix}") == 4
    assert out.count("SQL warehouse: wh-running") == 4

    disable_all_project_tracing(tmp_path)
    claude_after, codex_after, copilot_after, agy_after = get_all_agent_statuses(
        tmp_path
    )
    assert (claude_after["trace_location"], claude_after["sql_warehouse_id"]) == (
        None,
        None,
    )
    for st in (codex_after, copilot_after, agy_after):
        assert (st.trace_location, st.sql_warehouse_id) == (None, None)


def test_single_agent_uc_init_by_id_keeps_server_name(
    tmp_path: Path, monkeypatch, fake_databricks
):
    from typer.testing import CliRunner

    from claudetracing.cli import app

    monkeypatch.chdir(tmp_path)
    exp_id = fake_databricks.add_experiment("/Shared/existing")
    res = CliRunner().invoke(
        app,
        [
            "copilot", "init", "--experiment-id", exp_id, "--trace-location", "main.agents",
            "--sql-warehouse-id", "wh-running", "--yes",
        ],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert list(fake_databricks.experiments) == [exp_id]
    hook_env = json.loads(
        (tmp_path / ".github" / "hooks" / "mlflow-tracing.json").read_text()
    )["hooks"]["Stop"][0]["env"]
    assert hook_env["MLFLOW_EXPERIMENT_NAME"] == "/Shared/existing"
    assert hook_env["MLFLOW_TRACE_LOCATION"] == f"main.agents.{exp_id}"


def test_uc_init_rejects_non_databricks_and_keeps_config_on_failed_link(
    tmp_path: Path, monkeypatch, fake_databricks
):
    monkeypatch.chdir(tmp_path)
    assert (
        run_setup(
            agent="claude",
            tracking_uri="http://localhost:5000",
            trace_location="main.agents",
            yes=True,
        )
        == 1
    )
    assert not (tmp_path / ".claude").exists()

    create_settings_file(profile=None, experiment_path="kept", project_root=tmp_path)
    before = (tmp_path / ".claude" / "settings.json").read_text()
    fake_databricks.fail_link = "link refused"
    rc = run_setup(
        agent="all",
        profile="work",
        trace_location="main.agents",
        sql_warehouse_id="wh-running",
        yes=True,
    )
    assert rc == 1
    assert (tmp_path / ".claude" / "settings.json").read_text() == before
    assert not (tmp_path / ".codex").exists()


def test_hook_env_is_scoped_to_its_own_agent(tmp_path: Path):
    """A Copilot hook must not be redirected by the Claude config of the same project."""
    from claudetracing.copilot import configure_copilot
    from claudetracing.setup import read_tracing_env

    create_settings_file(
        profile=None,
        experiment_path="claude-exp",
        project_root=tmp_path,
        tracking_uri="https://claude.example.com",
        trace_location="main.claude.p",
    )
    configure_copilot(
        project_root=tmp_path,
        tracking_uri="https://copilot.example.com",
        experiment_id="5",
    )
    assert (
        read_tracing_env(tmp_path)["MLFLOW_TRACKING_URI"]
        == "https://claude.example.com"
    )
    scoped = read_tracing_env(tmp_path, agent="copilot")
    assert scoped["MLFLOW_TRACKING_URI"] == "https://copilot.example.com"
    assert "MLFLOW_TRACE_LOCATION" not in scoped
