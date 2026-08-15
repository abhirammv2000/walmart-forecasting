"""Tests for the dashboard's result loaders.

The dashboard rendering itself needs a running Streamlit server, so these cover
the data-loading helpers: they return None when an artifact is absent (the panel
shows a hint instead of crashing) and parse it when present. Skipped when
streamlit is not installed.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("streamlit")

from src import dashboard


def test_loaders_return_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "OUT", tmp_path)
    assert dashboard._load_csv("nope.csv") is None
    assert dashboard._load_json("nope.json") is None


def test_loaders_read_present_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "OUT", tmp_path)
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    (tmp_path / "t.json").write_text(json.dumps({"psi": 0.01}))
    df = dashboard._load_csv("t.csv")
    assert list(df.columns) == ["a", "b"] and len(df) == 1
    assert dashboard._load_json("t.json") == {"psi": 0.01}
