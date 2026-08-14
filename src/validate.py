"""Data-contract validation for the M5 inputs and the training slices.

A scheduled batch job fails on bad input in one of two ways. Either it stops
early with a clear message that names the problem, or it runs deep into pandas
and LightGBM and dies with something cryptic ("Input data must be 2 dimensional
and non empty") that a 3am pager can't act on. This module buys the first kind.

The checks are deliberately cheap (shapes, columns, day coverage, null and range
sanity) so they can run at the top of every pipeline stage. They validate the
raw competition frames as loaded by :mod:`src.data`, and the derived training
slice just before it reaches LightGBM. Nothing here depends on a validation
framework; the goal is a readable contract and a message an operator can act on.
"""
from __future__ import annotations

import re

import pandas as pd

from . import config


class DataContractError(ValueError):
    """Raised when an input frame violates an expected data contract.

    A distinct type so callers (and the orchestrator) can catch a bad-input
    condition specifically and mark the run failed-on-input rather than crashed.
    """


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataContractError(message)


def _day_columns(df: pd.DataFrame) -> list[int]:
    """Integer day indices from ``d_<N>`` columns, sorted ascending."""
    days = []
    for col in df.columns:
        m = re.fullmatch(r"d_(\d+)", str(col))
        if m:
            days.append(int(m.group(1)))
    return sorted(days)


# --------------------------------------------------------------------------- #
# Raw competition frames
# --------------------------------------------------------------------------- #
def validate_sales_wide(sales: pd.DataFrame, expect_last_day: int | None = None) -> None:
    """Validate the wide sales table (one row per series, one column per day).

    Parameters
    ----------
    sales:
        Frame as returned by :func:`src.data.load_sales_wide`.
    expect_last_day:
        If given, the table must cover exactly ``d_1 .. d_<expect_last_day>``.
        Use :data:`config.LAST_TRAIN_DAY_VALIDATION` (1913) for the validation
        file or :data:`config.LAST_TRAIN_DAY_EVALUATION` (1941) for evaluation.
    """
    _require(len(sales) > 0, "sales table is empty (0 rows)")

    missing_id = [c for c in config.ID_COLS if c not in sales.columns]
    _require(not missing_id, f"sales table missing identifier columns: {missing_id}")

    days = _day_columns(sales)
    _require(len(days) > 0, "sales table has no d_<N> day columns")
    _require(days[0] == 1, f"sales day columns must start at d_1, got d_{days[0]}")
    _require(
        days == list(range(1, days[-1] + 1)),
        f"sales day columns are not contiguous from d_1 to d_{days[-1]} "
        "(a gap would silently misalign the calendar join)",
    )

    n_series = sales["id"].nunique()
    _require(
        n_series == len(sales),
        f"duplicate series ids: {len(sales)} rows but {n_series} unique ids",
    )

    stores = set(sales["store_id"].unique())
    _require(
        stores == set(config.STORES),
        f"unexpected store set: {sorted(stores)} != {config.STORES}",
    )

    day_cols = [f"d_{d}" for d in days]
    n_null = int(sales[day_cols].isna().to_numpy().sum())
    _require(n_null == 0, f"sales table has {n_null} null day values (expected 0)")

    if expect_last_day is not None:
        _require(
            days[-1] == expect_last_day,
            f"sales table ends at d_{days[-1]}, expected d_{expect_last_day}",
        )


def validate_calendar(calendar: pd.DataFrame, min_last_day: int | None = None) -> None:
    """Validate the calendar frame as returned by :func:`src.data.load_calendar`.

    ``min_last_day`` (when given) asserts the calendar reaches at least that far;
    the calendar must cover every day the sales table and the forecast horizon
    reference, or the feature join drops rows without warning.
    """
    _require(len(calendar) > 0, "calendar is empty (0 rows)")
    for col in ("d", "d_int", "date", "wm_yr_wk"):
        _require(col in calendar.columns, f"calendar missing required column '{col}'")

    days = sorted(calendar["d_int"].tolist())
    _require(days[0] == 1, f"calendar must start at d_1, got d_{days[0]}")
    _require(
        days == list(range(1, days[-1] + 1)),
        "calendar d_int values are not contiguous from d_1",
    )
    _require(
        calendar["d_int"].is_unique,
        "calendar has duplicate d_int values (one row per day expected)",
    )
    for snap in ("snap_CA", "snap_TX", "snap_WI"):
        _require(snap in calendar.columns, f"calendar missing SNAP flag '{snap}'")

    if min_last_day is not None:
        _require(
            days[-1] >= min_last_day,
            f"calendar reaches only d_{days[-1]}, need at least d_{min_last_day} "
            "to cover the forecast horizon",
        )


def validate_prices(prices: pd.DataFrame) -> None:
    """Validate the weekly (store, item) selling-price frame."""
    _require(len(prices) > 0, "prices table is empty (0 rows)")
    for col in ("store_id", "item_id", "wm_yr_wk", "sell_price"):
        _require(col in prices.columns, f"prices missing required column '{col}'")

    n_null = int(prices["sell_price"].isna().sum())
    _require(n_null == 0, f"prices has {n_null} null sell_price values (expected 0)")
    _require(
        (prices["sell_price"] > 0).all(),
        "prices contains non-positive sell_price values (price must be > 0)",
    )


# --------------------------------------------------------------------------- #
# Derived training slice (the empty-fold guard)
# --------------------------------------------------------------------------- #
def validate_train_slice(
    n_train_rows: int,
    n_valid_rows: int,
    fold: str,
    train_start_day: int,
    last_train_day: int,
) -> None:
    """Guard the train/early-stop slices before they reach LightGBM.

    An empty slice is the most common operator mistake: a ``train_start_day``
    past the fold's window, or a fold whose window falls outside the cached
    feature range. LightGBM reports this as "Input data must be 2 dimensional
    and non empty", which gives no hint at the actual cause. This turns it into a
    message that names the fold and the day boundaries so it can be fixed without
    a debugger.
    """
    if n_train_rows == 0:
        raise DataContractError(
            f"fold '{fold}': training slice is empty. train_start_day="
            f"{train_start_day} produces no rows before the early-stop window "
            f"(fold last_train_day={last_train_day}). Lower --train-start-day, or "
            "rebuild the feature cache with a --day-floor that covers this fold."
        )
    if n_valid_rows == 0:
        raise DataContractError(
            f"fold '{fold}': early-stop (validation) slice is empty for "
            f"last_train_day={last_train_day}. The feature cache likely does not "
            "reach this fold's window; rebuild it with a lower --day-floor."
        )
