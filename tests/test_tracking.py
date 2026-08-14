"""Tests for the MLflow tracking / model-registry wrapper.

These point MLflow at a temporary local file store (no server, no cloud) and
assert that params and metrics land on the run, that a LightGBM model registers a
version, and that the production alias resolves to it. The wrapper must also be a
clean no-op when tracking is disabled, so the training code can call it
unconditionally.

Skipped when mlflow is not installed, so the rest of the suite still runs in a
minimal environment.
"""
from __future__ import annotations

import numpy as np
import pytest

mlflow = pytest.importorskip("mlflow")

from src import tracking


@pytest.fixture()
def local_store(tmp_path, monkeypatch):
    """Route MLflow at a throwaway file store for the duration of one test."""
    db = (tmp_path / "mlflow.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db}")
    monkeypatch.delenv("MLFLOW_DISABLED", raising=False)
    return tmp_path


# --------------------------------------------------------------------------- #
# Enable / disable behaviour
# --------------------------------------------------------------------------- #
def test_disabled_is_a_noop(monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLED", "1")
    assert tracking.is_enabled() is False
    # None of these should raise or create a run when disabled.
    with tracking.start_run("x", params={"a": 1}) as run:
        assert run is None
        tracking.log_metrics({"m": 1.0})
    assert tracking.log_and_register_lightgbm(object()) is None


# --------------------------------------------------------------------------- #
# Params + metrics
# --------------------------------------------------------------------------- #
def test_params_and_metrics_are_logged(local_store):
    exp = "test-exp-metrics"
    with tracking.start_run("run-a", params={"train_start_day": 300},
                            tags={"desc": "unit test"}, experiment=exp):
        tracking.log_metrics({"wrmsse_cv1": 0.70, "cv_mean": 0.62})

    client = mlflow.tracking.MlflowClient()
    runs = client.search_runs(client.get_experiment_by_name(exp).experiment_id)
    assert len(runs) == 1
    r = runs[0]
    assert r.data.params["train_start_day"] == "300"
    assert r.data.tags["desc"] == "unit test"
    assert r.data.metrics["cv_mean"] == pytest.approx(0.62)
    assert r.data.metrics["wrmsse_cv1"] == pytest.approx(0.70)


# --------------------------------------------------------------------------- #
# Model registry + alias
# --------------------------------------------------------------------------- #
def test_register_model_and_promote_alias(local_store):
    import lightgbm as lgb

    # A trivial one-tree booster is enough to exercise log/register/alias.
    x = np.arange(40, dtype=float).reshape(-1, 1)
    y = (x.ravel() > 20).astype(float)
    booster = lgb.train({"objective": "regression", "verbose": -1},
                        lgb.Dataset(x, label=y), num_boost_round=1)

    name = "test-registered-model"
    with tracking.start_run("train", experiment="test-exp-registry"):
        uri = tracking.log_and_register_lightgbm(booster, registered_name=name)
    assert uri is not None

    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{name}'")
    assert len(versions) == 1
    version = versions[0].version

    tracking.promote_model(name, version, alias="production")
    resolved = client.get_model_version_by_alias(name, "production")
    assert resolved.version == version
