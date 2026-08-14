"""Tests for the data-contract validation layer.

These build tiny synthetic frames (no real M5 files needed, so they run in CI)
and assert that a valid frame passes and each specific violation raises a
DataContractError whose type callers can catch. The empty-fold guard is the one
that turns a real, previously-cryptic failure into a clear message.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.validate import (
    DataContractError,
    validate_calendar,
    validate_prices,
    validate_sales_wide,
    validate_train_slice,
)


# --------------------------------------------------------------------------- #
# Fixtures: minimal but contract-valid frames
# --------------------------------------------------------------------------- #
def _sales_wide(last_day: int = 5) -> pd.DataFrame:
    """One series per store, days d_1..d_last_day, all zeros."""
    rows = []
    for store in config.STORES:
        state = store.split("_")[0]
        row = {
            "id": f"ITEM_1_{store}_evaluation",
            "item_id": "ITEM_1",
            "dept_id": "DEPT_1",
            "cat_id": "CAT_1",
            "store_id": store,
            "state_id": state,
        }
        for d in range(1, last_day + 1):
            row[f"d_{d}"] = 0
        rows.append(row)
    return pd.DataFrame(rows)


def _calendar(last_day: int = 5) -> pd.DataFrame:
    return pd.DataFrame({
        "d": [f"d_{d}" for d in range(1, last_day + 1)],
        "d_int": list(range(1, last_day + 1)),
        "date": pd.date_range("2011-01-29", periods=last_day).astype(str),
        "wm_yr_wk": [11101] * last_day,
        "snap_CA": [0] * last_day,
        "snap_TX": [0] * last_day,
        "snap_WI": [0] * last_day,
    })


def _prices() -> pd.DataFrame:
    return pd.DataFrame({
        "store_id": ["CA_1"],
        "item_id": ["ITEM_1"],
        "wm_yr_wk": [11101],
        "sell_price": [4.5],
    })


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #
def test_valid_frames_pass():
    validate_sales_wide(_sales_wide(5), expect_last_day=5)
    validate_calendar(_calendar(5), min_last_day=5)
    validate_prices(_prices())


# --------------------------------------------------------------------------- #
# Sales contract
# --------------------------------------------------------------------------- #
def test_empty_sales_rejected():
    with pytest.raises(DataContractError, match="empty"):
        validate_sales_wide(_sales_wide(5).iloc[0:0])


def test_missing_identifier_column_rejected():
    bad = _sales_wide(5).drop(columns=["state_id"])
    with pytest.raises(DataContractError, match="identifier"):
        validate_sales_wide(bad)


def test_non_contiguous_days_rejected():
    bad = _sales_wide(5).drop(columns=["d_3"])
    with pytest.raises(DataContractError, match="contiguous"):
        validate_sales_wide(bad)


def test_null_day_value_rejected():
    bad = _sales_wide(5)
    bad.loc[0, "d_2"] = None
    with pytest.raises(DataContractError, match="null"):
        validate_sales_wide(bad)


def test_wrong_store_set_rejected():
    bad = _sales_wide(5)
    bad.loc[0, "store_id"] = "CA_9"
    with pytest.raises(DataContractError, match="store set"):
        validate_sales_wide(bad)


def test_duplicate_series_rejected():
    base = _sales_wide(5)
    bad = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="duplicate"):
        validate_sales_wide(bad)


def test_wrong_last_day_rejected():
    with pytest.raises(DataContractError, match="expected d_1941"):
        validate_sales_wide(_sales_wide(5), expect_last_day=1941)


# --------------------------------------------------------------------------- #
# Calendar contract
# --------------------------------------------------------------------------- #
def test_calendar_too_short_rejected():
    with pytest.raises(DataContractError, match="at least"):
        validate_calendar(_calendar(5), min_last_day=10)


def test_calendar_missing_snap_rejected():
    bad = _calendar(5).drop(columns=["snap_TX"])
    with pytest.raises(DataContractError, match="SNAP"):
        validate_calendar(bad)


# --------------------------------------------------------------------------- #
# Prices contract
# --------------------------------------------------------------------------- #
def test_non_positive_price_rejected():
    bad = _prices()
    bad.loc[0, "sell_price"] = 0.0
    with pytest.raises(DataContractError, match="non-positive"):
        validate_prices(bad)


# --------------------------------------------------------------------------- #
# Empty-fold guard (the headline)
# --------------------------------------------------------------------------- #
def test_empty_train_slice_names_the_fold():
    with pytest.raises(DataContractError, match="cv1.*training slice is empty"):
        validate_train_slice(0, 100, fold="cv1", train_start_day=1830,
                             last_train_day=1829)


def test_empty_valid_slice_rejected():
    with pytest.raises(DataContractError, match="early-stop"):
        validate_train_slice(100, 0, fold="cv2", train_start_day=300,
                             last_train_day=1857)


def test_nonempty_slices_pass():
    # Returns None (no raise) when both slices have rows.
    assert validate_train_slice(100, 50, fold="cv1", train_start_day=300,
                                last_train_day=1829) is None
