"""Experiment tracking and model registry via MLflow.

MLflow is the near-universal answer for two production needs: a tracking server
that records every run's parameters and metrics, and a model registry that
versions trained models and moves them through lifecycle stages (Staging ->
Production). This module is the project's thin wrapper over both.

Two design choices keep it safe to depend on:

* **Lazy import.** ``mlflow`` is imported only when a tracking function is
  actually called, so the training and scoring code never hard-depends on it at
  import time. A run with tracking switched off behaves exactly as before.
* **Local by default, cloud by env var.** With nothing configured, runs log to a
  local SQLite backend (``mlflow.db``), so the whole thing is runnable on a laptop
  with no server. (MLflow 3 put the old ``./mlruns`` file store into maintenance
  mode and requires a database backend for the model registry, so SQLite is the
  modern local default.) Point ``MLFLOW_TRACKING_URI`` at a hosted tracking server
  (self-managed on RDS/Postgres, Databricks, or SageMaker-managed MLflow) and the
  same code logs there instead. That is the only change needed to go from local
  to cloud.

The existing CSV experiment ledger (``docs/experiments.md``) stays as the
human-readable record; MLflow adds the queryable, model-linked one.
"""
from __future__ import annotations

import importlib.util
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from . import config

DEFAULT_EXPERIMENT = "walmart-forecasting"


def is_enabled() -> bool:
    """True when tracking should run.

    Enabled if ``mlflow`` is importable. Set ``MLFLOW_DISABLED=1`` to force it off
    (useful in a fast smoke run or a test that should not touch the store).
    """
    if os.environ.get("MLFLOW_DISABLED") == "1":
        return False
    return importlib.util.find_spec("mlflow") is not None


def _tracking_uri() -> str:
    """Remote server if configured, else a local SQLite backend under the repo."""
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    return f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}"


def _configure(experiment: str) -> None:
    import mlflow
    mlflow.set_tracking_uri(_tracking_uri())
    mlflow.set_experiment(experiment)


@contextmanager
def start_run(run_name: str, params: dict | None = None,
              tags: dict | None = None,
              experiment: str = DEFAULT_EXPERIMENT) -> Iterator[object]:
    """Open an MLflow run, log ``params``/``tags``, and yield it.

    A no-op context manager when tracking is disabled, so call sites can wrap a
    stage unconditionally::

        with tracking.start_run("baseline", params={...}) as run:
            ... train ...
            tracking.log_metrics({"wrmsse": score})

    Yields the active run when enabled, else ``None``.
    """
    if not is_enabled():
        yield None
        return

    import mlflow
    _configure(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params(params)
        if tags:
            mlflow.set_tags(tags)
        yield run


def log_metrics(metrics: dict, step: int | None = None) -> None:
    """Log numeric metrics to the active run (no-op when disabled)."""
    if not is_enabled():
        return
    import mlflow
    if mlflow.active_run() is None:
        return
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)


def log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    """Attach a file (a plot, a submission, a metrics CSV) to the active run."""
    if not is_enabled():
        return
    import mlflow
    if mlflow.active_run() is None:
        return
    mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_and_register_lightgbm(booster, name: str = "model",
                              registered_name: str | None = None) -> str | None:
    """Log a LightGBM Booster and (optionally) register it in the Model Registry.

    Registering creates a new version under ``registered_name`` that a promotion
    step can later point an alias at. Returns the model URI, or None when tracking
    is disabled.
    """
    if not is_enabled():
        return None
    import mlflow
    import mlflow.lightgbm
    if mlflow.active_run() is None:
        return None
    # MLflow 3.x: log_model takes `name` (the old `artifact_path` is deprecated).
    mlflow.lightgbm.log_model(booster, name=name,
                              registered_model_name=registered_name)
    return f"runs:/{mlflow.active_run().info.run_id}/{name}"


def promote_model(registered_name: str, version: int | str,
                  alias: str = "production") -> None:
    """Point a registry alias at a model version (the deployment gate).

    MLflow 3 replaced the old Staging/Production *stages* with *aliases*: a
    deployment serves whatever ``@production`` currently resolves to, and
    promoting a new model is just moving that alias to the new version. Exactly
    one version holds the alias at a time, so there is no ambiguity about what is
    live.
    """
    if not is_enabled():
        return
    from mlflow.tracking import MlflowClient
    _configure(DEFAULT_EXPERIMENT)
    MlflowClient().set_registered_model_alias(
        name=registered_name, alias=alias, version=str(version))
