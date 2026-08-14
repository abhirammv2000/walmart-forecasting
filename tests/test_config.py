"""Tests for the environment-overridable configuration.

A scheduled deployment sets paths and run parameters by environment variable
rather than editing code. These assert the overrides take effect and, crucially,
that defaults are restored afterward so the reload cannot leak tmp paths into the
rest of the suite.
"""
from __future__ import annotations

import importlib
import os

from src import config

ENV_VARS = [
    "WALMART_DATA_DIR", "WALMART_OUTPUT_DIR", "WALMART_TRAIN_START_DAY",
    "WALMART_UNDERAGE_FRAC", "WALMART_OVERAGE_FRAC",
]


def test_defaults_reproduce_documented_values():
    assert config.TRAIN_START_DAY == 1300
    assert config.UNDERAGE_FRAC == 0.30
    assert config.OVERAGE_FRAC == 0.03
    assert config.DATA_DIR == config.ROOT / "data"


def test_env_overrides_paths_and_params(tmp_path):
    saved = {k: os.environ.get(k) for k in ENV_VARS}
    try:
        os.environ["WALMART_DATA_DIR"] = str(tmp_path / "data")
        os.environ["WALMART_OUTPUT_DIR"] = str(tmp_path / "out")
        os.environ["WALMART_TRAIN_START_DAY"] = "500"
        os.environ["WALMART_UNDERAGE_FRAC"] = "0.50"
        os.environ["WALMART_OVERAGE_FRAC"] = "0.05"
        importlib.reload(config)

        assert config.DATA_DIR == tmp_path / "data"
        assert config.OUTPUT_DIR == tmp_path / "out"
        # Derived paths follow the overridden output dir.
        assert config.MODEL_DIR == tmp_path / "out" / "models"
        assert config.TRAIN_START_DAY == 500
        assert config.UNDERAGE_FRAC == 0.50
        assert config.OVERAGE_FRAC == 0.05
    finally:
        # Restore the real environment and reload, so no other test sees tmp paths.
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(config)

    assert config.DATA_DIR == config.ROOT / "data"
    assert config.TRAIN_START_DAY == 1300
