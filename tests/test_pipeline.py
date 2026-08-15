"""Tests for the batch-pipeline runner.

The runner accepts an injectable ``runner`` callable, so these drive the
orchestration machinery (order, fail-fast, skip-after-failure, manifest, stage
selection) with fake stages and never spawn a subprocess or touch the M5 data.
"""
from __future__ import annotations

import json

import pytest

from src import pipeline as pl


def _stages(*names):
    return [pl.Stage(n, argv=[f"src.{n}"]) for n in names]


# --------------------------------------------------------------------------- #
# Ordering and success
# --------------------------------------------------------------------------- #
def test_stages_run_in_order(tmp_path):
    seen = []

    def fake(stage):
        seen.append(stage.name)
        return 0

    m = pl.run_pipeline(_stages("a", "b", "c"), mode="validation", dry_run=False,
                        runner=fake, runs_dir=tmp_path)
    assert seen == ["a", "b", "c"]
    assert m.status == "succeeded"
    assert [s.status for s in m.stages] == ["ok", "ok", "ok"]


def test_dry_run_executes_nothing(tmp_path):
    def fake(stage):
        raise AssertionError("runner must not be called in a dry run")

    m = pl.run_pipeline(_stages("a", "b"), mode="validation", dry_run=True,
                        runner=fake, runs_dir=tmp_path)
    assert m.status == "planned"
    assert all(s.status == "skipped" for s in m.stages)


# --------------------------------------------------------------------------- #
# Failure semantics
# --------------------------------------------------------------------------- #
def test_failure_stops_the_pipeline(tmp_path):
    seen = []

    def fake(stage):
        seen.append(stage.name)
        return 2 if stage.name == "b" else 0

    m = pl.run_pipeline(_stages("a", "b", "c"), mode="validation", dry_run=False,
                        runner=fake, runs_dir=tmp_path)

    # "c" must never run once "b" fails.
    assert seen == ["a", "b"]
    assert m.status == "failed"
    statuses = {s.name: s.status for s in m.stages}
    assert statuses == {"a": "ok", "b": "failed", "c": "skipped"}
    failed = next(s for s in m.stages if s.name == "b")
    assert failed.returncode == 2


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def test_manifest_is_written_and_wellformed(tmp_path):
    m = pl.run_pipeline(_stages("a", "b"), mode="evaluation", dry_run=False,
                        runner=lambda s: 0, runs_dir=tmp_path)
    path = tmp_path / m.run_id / "manifest.json"
    assert path.exists()
    doc = json.loads(path.read_text())
    assert doc["mode"] == "evaluation"
    assert doc["status"] == "succeeded"
    assert [s["name"] for s in doc["stages"]] == ["a", "b"]


# --------------------------------------------------------------------------- #
# Stage selection
# --------------------------------------------------------------------------- #
def test_select_subset_preserves_canonical_order():
    stages = _stages("validate", "baseline", "inventory")
    got = pl.select_stages(stages, only=["inventory", "validate"], start_from=None)
    assert [s.name for s in got] == ["validate", "inventory"]


def test_select_from_resumes_onward():
    stages = _stages("validate", "baseline", "inventory")
    got = pl.select_stages(stages, only=None, start_from="baseline")
    assert [s.name for s in got] == ["baseline", "inventory"]


def test_unknown_stage_is_rejected():
    stages = _stages("validate", "baseline")
    with pytest.raises(ValueError, match="unknown stage"):
        pl.select_stages(stages, only=["nope"], start_from=None)
    with pytest.raises(ValueError, match="unknown --from"):
        pl.select_stages(stages, only=None, start_from="nope")


def test_default_stages_are_in_canonical_order():
    stages = pl.default_stages("validation", train_start_day=1300,
                               quantiles_glob="outputs/predictions/q_*.parquet")
    assert [s.name for s in stages] == ["validate", "baseline", "inventory",
                                        "drift", "report"]
    # validate must be first so bad input is caught before any heavy compute.
    assert stages[0].name == "validate"
