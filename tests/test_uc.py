"""Unity Catalog location parsing, warehouse resolution and experiment binding against a fake workspace."""

import os

import pytest

from claudetracing.uc import (
    UcBindingError,
    UcLocationError,
    ensure_uc_binding,
    get_uc_binding,
    parse_uc_location,
    resolve_sql_warehouse_id,
)


def test_parse_location_forms():
    two = parse_uc_location(" main . agents ")
    assert (two.catalog_name, two.schema_name, two.table_prefix) == (
        "main",
        "agents",
        None,
    )
    three = parse_uc_location("main.agents.0042")
    assert three.full_table_prefix == "main.agents.0042"  # numeric prefix kept verbatim

    for bad in ("main", "main..x", "a.b.c.d", "", "main.agents."):
        with pytest.raises(UcLocationError):
            parse_uc_location(bad)
    with pytest.raises(UcLocationError, match="physical table"):
        parse_uc_location("main.agents.linear_otel_spans")
    with pytest.raises(UcLocationError, match="explicit table prefix"):
        parse_uc_location("main.agents", require_prefix=True)


def test_two_part_location_binds_with_experiment_id_prefix(fake_databricks):
    binding = ensure_uc_binding(
        "databricks://work",
        experiment_name="/Workspace/Shared/coding-agents",
        trace_location="main.agents",
        sql_warehouse_id="wh-running",
    )
    exp_id = binding.experiment_id
    assert binding.full_table_prefix == f"main.agents.{exp_id}"
    assert (
        binding.location.full_otel_spans_table_name
        == f"main.agents.{exp_id}_otel_spans"
    )
    assert fake_databricks.location_requests[0]["sql_warehouse_id"] == "wh-running"
    assert fake_databricks.link_requests == [exp_id]

    # Rerun reuses the verified binding: no new location or link calls.
    again = ensure_uc_binding(
        "databricks://work",
        experiment_name="/Workspace/Shared/coding-agents",
        trace_location="main.agents",
        sql_warehouse_id="wh-running",
    )
    assert again.full_table_prefix == binding.full_table_prefix
    assert len(fake_databricks.location_requests) == 1
    assert fake_databricks.link_requests == [exp_id]

    assert (
        get_uc_binding(
            "databricks://work", experiment_id=exp_id, expected_location="main.agents"
        ).full_table_prefix
        == binding.full_table_prefix
    )


def test_conflicting_and_legacy_bindings_rejected(fake_databricks):
    linked = fake_databricks.add_experiment("/Shared/linked")
    fake_databricks.link(linked, "main.other.prefix")
    with pytest.raises(UcBindingError, match="already linked to 'main.other.prefix'"):
        ensure_uc_binding(
            "databricks",
            experiment_id=linked,
            trace_location="main.agents.prefix",
            sql_warehouse_id="wh-running",
        )

    legacy = fake_databricks.add_experiment(
        "/Shared/legacy",
        tags={"mlflow.experiment.databricksTraceDestinationPath": "main.agents"},
    )
    with pytest.raises(UcBindingError, match="schema-level location 'main.agents'"):
        get_uc_binding(
            "databricks", experiment_id=legacy, expected_location="main.agents"
        )
    assert fake_databricks.link_requests == []


def test_id_only_does_not_create_default_name(fake_databricks):
    exp_id = fake_databricks.add_experiment("/Shared/existing")
    binding = ensure_uc_binding(
        "databricks",
        experiment_id=exp_id,
        trace_location="main.agents",
        sql_warehouse_id="wh-running",
    )
    assert binding.experiment_name == "/Shared/existing"
    assert list(fake_databricks.experiments) == [exp_id]

    with pytest.raises(UcBindingError, match="is named '/Shared/existing'"):
        ensure_uc_binding(
            "databricks",
            experiment_id=exp_id,
            experiment_name="/Shared/other",
            trace_location="main.agents",
            sql_warehouse_id="wh-running",
        )


def test_link_failure_reports_created_experiment_and_rerun_resumes(fake_databricks):
    fake_databricks.fail_link = "binding at creation time only"
    with pytest.raises(UcBindingError) as excinfo:
        ensure_uc_binding(
            "databricks",
            experiment_name="/Shared/new",
            trace_location="main.agents",
            sql_warehouse_id="wh-running",
        )
    (exp_id,) = fake_databricks.experiments
    assert f"ID {exp_id}" in str(excinfo.value)
    assert "binding at creation time only" in str(excinfo.value)

    fake_databricks.fail_link = None
    binding = ensure_uc_binding(
        "databricks",
        experiment_name="/Shared/new",
        trace_location="main.agents",
        sql_warehouse_id="wh-running",
    )
    assert binding.experiment_id == exp_id
    assert len(fake_databricks.experiments) == 1


def test_warehouse_resolution_order_and_discovery(fake_databricks, monkeypatch):
    assert (
        resolve_sql_warehouse_id("databricks", explicit="flag", configured="cfg")
        == "flag"
    )
    monkeypatch.setenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID", "env")
    assert resolve_sql_warehouse_id("databricks", configured="cfg") == "env"
    monkeypatch.delenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID")
    assert resolve_sql_warehouse_id("databricks", configured="cfg") == "cfg"

    fake_databricks.warehouses = {"wh-stopped": "STOPPED", "wh-running": "RUNNING"}
    assert resolve_sql_warehouse_id("databricks://work") == "wh-running"
    assert "DATABRICKS_CONFIG_PROFILE" not in os.environ
    fake_databricks.warehouses = {"wh-stopped": "STOPPED"}
    assert resolve_sql_warehouse_id("databricks") == "wh-stopped"
    fake_databricks.warehouses = {}
    assert resolve_sql_warehouse_id("databricks") is None
    assert resolve_sql_warehouse_id("http://localhost:5000") is None


def test_explicit_warehouse_denial_is_not_retried_elsewhere(fake_databricks):
    fake_databricks.denied_warehouses = {"wh-denied"}
    with pytest.raises(UcBindingError, match="wh-denied"):
        ensure_uc_binding(
            "databricks",
            experiment_name="/Shared/x",
            trace_location="main.agents",
            sql_warehouse_id="wh-denied",
        )
    assert fake_databricks.experiments == {}
    assert fake_databricks.location_requests == []
