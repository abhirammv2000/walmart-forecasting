"""Airflow DAG-integrity test.

Standard for any Airflow codebase: import the DAG and assert it parses, has no
cycle, and wires the stages in the intended order. This catches a broken DAG at
CI time instead of when the scheduler tries to load it. Skipped when Airflow is
not installed (it is the orchestrator's runtime, kept out of the model image), so
the rest of the suite still runs.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("airflow.models")

from airflow.models import DagBag

DAG_DIR = Path(__file__).resolve().parents[1] / "airflow" / "dags"


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAG_DIR), include_examples=False)


def test_dag_imports_without_errors(dagbag):
    assert dagbag.import_errors == {}, f"DAG import errors: {dagbag.import_errors}"


def test_expected_dag_is_present(dagbag):
    assert "walmart_forecasting_batch" in dagbag.dags


def test_stage_order_and_no_cycle(dagbag):
    dag = dagbag.dags["walmart_forecasting_batch"]
    # A linear chain of the six stages, validate first, drift last.
    task_ids = {t.task_id for t in dag.tasks}
    assert task_ids == {"validate", "features", "train_point",
                        "train_quantile", "inventory", "drift"}

    validate = dag.get_task("validate")
    assert validate.upstream_task_ids == set()
    assert validate.downstream_task_ids == {"features"}

    drift = dag.get_task("drift")
    assert drift.downstream_task_ids == set()
