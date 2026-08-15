"""Tests for the local/S3 storage abstraction.

The S3 URI parsing and join logic are pinned directly, and the local backend is
round-tripped for real (upload/download/parquet) in a tmp dir. The live S3 path
is exercised separately against a real bucket after the infrastructure exists;
here we keep it dependency-free so it runs in CI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import storage


# --------------------------------------------------------------------------- #
# URI handling
# --------------------------------------------------------------------------- #
def test_split_s3_parses_bucket_and_key():
    assert storage.split_s3("s3://my-bucket/a/b/c.parquet") == ("my-bucket", "a/b/c.parquet")
    assert storage.split_s3("s3://only-bucket") == ("only-bucket", "")


def test_split_s3_rejects_non_s3():
    with pytest.raises(ValueError, match="not an s3 uri"):
        storage.split_s3("/local/path")


def test_join_s3_uses_forward_slashes():
    assert storage.join("s3://b/root", "sub", "f.parquet") == "s3://b/root/sub/f.parquet"
    assert storage.join("s3://b/root/", "x") == "s3://b/root/x"


def test_join_local_uses_path_semantics(tmp_path):
    joined = storage.join(str(tmp_path), "sub", "f.parquet")
    assert joined.endswith("f.parquet")
    assert "sub" in joined


# --------------------------------------------------------------------------- #
# Local backend round-trips
# --------------------------------------------------------------------------- #
def test_upload_download_local(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("hello")
    uri = str(tmp_path / "nested" / "dst.txt")

    storage.upload_file(str(src), uri)
    assert storage.exists(uri)

    back = storage.download_file(uri, str(tmp_path / "back.txt"))
    assert (tmp_path / "back.txt").read_text() == "hello"
    assert back == str(tmp_path / "back.txt")


def test_parquet_round_trip_local(tmp_path):
    df = pd.DataFrame({"a": np.arange(5), "b": list("vwxyz")})
    uri = str(tmp_path / "out" / "df.parquet")
    storage.write_parquet(df, uri)
    got = storage.read_parquet(uri)
    pd.testing.assert_frame_equal(df, got)


def test_missing_local_file_does_not_exist(tmp_path):
    assert storage.exists(str(tmp_path / "nope.txt")) is False


def test_artifacts_root_env_override(monkeypatch):
    monkeypatch.setenv("WALMART_ARTIFACTS_URI", "s3://bucket/runs")
    assert storage.artifacts_root() == "s3://bucket/runs"
    monkeypatch.delenv("WALMART_ARTIFACTS_URI", raising=False)
    # Falls back to the local output dir when unset.
    assert not storage.artifacts_root().startswith("s3://")
