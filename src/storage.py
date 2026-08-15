"""Storage abstraction over local paths and S3.

A batch pipeline runs the same code on a laptop (local disk) and in the cloud
(S3), so the stages should not care which they are writing to. This module gives
one set of functions that accept either a filesystem path or an ``s3://bucket/key``
URI and do the right thing, so a stage writes ``storage.write_parquet(df, uri)``
and the deployment decides whether ``uri`` is local or S3 via configuration.

The artifact root is configurable: ``WALMART_ARTIFACTS_URI`` (e.g.
``s3://walmart-forecasting-dev-artifacts-<acct>/runs``) points every artifact at
the versioned bucket; unset, it falls back to the local ``outputs`` directory, so
nothing here forces a cloud dependency for a local run.

boto3 is imported lazily, so importing this module (and running the local path of
the tests) needs no AWS SDK installed.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import config


def _is_s3(uri: str) -> bool:
    return str(uri).startswith("s3://")


def split_s3(uri: str) -> tuple[str, str]:
    """Split ``s3://bucket/key/parts`` into ``("bucket", "key/parts")``."""
    if not _is_s3(uri):
        raise ValueError(f"not an s3 uri: {uri}")
    rest = uri[len("s3://"):]
    bucket, _, key = rest.partition("/")
    if not bucket:
        raise ValueError(f"s3 uri has no bucket: {uri}")
    return bucket, key


def _s3_client():
    """Lazily build a boto3 S3 client honouring AWS_PROFILE / default creds."""
    import boto3
    return boto3.client("s3")


def artifacts_root() -> str:
    """Base URI for run artifacts: the S3 bucket if configured, else local."""
    return os.environ.get("WALMART_ARTIFACTS_URI") or str(config.OUTPUT_DIR)


def join(root: str, *parts: str) -> str:
    """Join URI parts with forward slashes for S3, or a path join for local."""
    if _is_s3(root):
        tail = "/".join(p.strip("/") for p in parts)
        return f"{root.rstrip('/')}/{tail}" if tail else root
    return str(Path(root, *parts))


# --------------------------------------------------------------------------- #
# File-level operations (work on either backend)
# --------------------------------------------------------------------------- #
def exists(uri: str) -> bool:
    if _is_s3(uri):
        import botocore.exceptions
        bucket, key = split_s3(uri)
        try:
            _s3_client().head_object(Bucket=bucket, Key=key)
            return True
        except botocore.exceptions.ClientError:
            return False
    return Path(uri).exists()


def upload_file(local_path: str, uri: str) -> str:
    """Copy a local file to ``uri`` (S3 put or local copy). Returns ``uri``."""
    if _is_s3(uri):
        bucket, key = split_s3(uri)
        _s3_client().upload_file(str(local_path), bucket, key)
    else:
        dst = Path(uri)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(local_path) != dst:
            shutil.copyfile(local_path, dst)
    return uri


def download_file(uri: str, local_path: str) -> str:
    """Fetch ``uri`` to a local path (S3 get or local copy). Returns the path."""
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _is_s3(uri):
        bucket, key = split_s3(uri)
        _s3_client().download_file(bucket, key, str(dst))
    elif Path(uri) != dst:
        shutil.copyfile(uri, dst)
    return str(dst)


# --------------------------------------------------------------------------- #
# DataFrame convenience (parquet round-trips through a temp file for S3)
# --------------------------------------------------------------------------- #
def write_parquet(df, uri: str) -> str:
    """Write a DataFrame to parquet at ``uri`` (local or S3)."""
    if _is_s3(uri):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            df.to_parquet(tmp_path, index=False)
            upload_file(tmp_path, uri)
        finally:
            os.unlink(tmp_path)
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(uri, index=False)
    return uri


def read_parquet(uri: str):
    """Read a parquet file from ``uri`` (local or S3) into a DataFrame."""
    import pandas as pd
    if _is_s3(uri):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            download_file(uri, tmp_path)
            return pd.read_parquet(tmp_path)
        finally:
            os.unlink(tmp_path)
    return pd.read_parquet(uri)
