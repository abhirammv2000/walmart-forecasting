"""WAPE (Weighted Absolute Percentage Error) evaluation across the hierarchy.

WAPE = sum(|actual - forecast|) / sum(|actual|). Unlike MAPE it is defined on
zero-heavy intermittent demand (no division by per-day actuals, which are often
zero here). It is the interpretable, business-facing companion to the project's
headline WRMSSE: a single "what fraction of demand did we get wrong" number.

WAPE depends strongly on the aggregation level, because errors cancel as you sum
across series. This module reports it at every M5 hierarchy level so a claim is
always stated at a level, never as a bare number.

Run::

    python -m src.wape --predictions outputs/predictions/baseline_validation.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config, data

VAL_DAYS = list(range(1914, 1942))
REF_DAYS = list(range(1886, 1914))          # 28 days before the horizon
WEEK_DAYS = list(range(1907, 1914))         # last observed week
GROUP_KEYS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

LEVELS = [
    ("total", None),
    ("state", ["state_id"]),
    ("store", ["store_id"]),
    ("category", ["cat_id"]),
    ("department", ["dept_id"]),
    ("item", ["item_id"]),
    ("item_store", ["item_id", "store_id"]),
]


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error over any matching arrays."""
    denom = np.abs(actual).sum()
    if denom == 0:
        raise ValueError("WAPE undefined: actuals sum to zero")
    return float(np.abs(actual - forecast).sum() / denom)


def _aggregate(matrix: np.ndarray, meta: pd.DataFrame, keys) -> np.ndarray:
    """Sum a (series x horizon) matrix to (groups x horizon) by id columns."""
    if keys is None:
        return matrix.sum(axis=0, keepdims=True)
    frame = pd.concat([meta[keys].reset_index(drop=True),
                       pd.DataFrame(matrix)], axis=1)
    return frame.groupby(keys, observed=True).sum().to_numpy()


def evaluate(pred_wide: pd.DataFrame, truth_wide: pd.DataFrame) -> pd.DataFrame:
    """WAPE per hierarchy level for the model and two naive baselines.

    Both frames must carry the id columns and the validation-day columns. The
    model rows are aligned to the truth on (item_id, store_id), since the wide
    ``id`` differs by an _evaluation/_validation suffix.
    """
    val_cols = [f"d_{d}" for d in VAL_DAYS]
    ref_cols = [f"d_{d}" for d in REF_DAYS]
    week_cols = [f"d_{d}" for d in WEEK_DAYS]

    truth = truth_wide.sort_values(["item_id", "store_id"]).reset_index(drop=True)
    pred = pred_wide.sort_values(["item_id", "store_id"]).reset_index(drop=True)
    if not (pred["item_id"].to_numpy() == truth["item_id"].to_numpy()).all():
        raise ValueError("prediction and truth series do not align on item_id")

    A = truth[val_cols].to_numpy(float)
    F_model = pred[val_cols].to_numpy(float)
    F_snaive = np.tile(truth[week_cols].to_numpy(float), (1, 4))     # repeat last week
    F_mean = np.repeat(truth[ref_cols].to_numpy(float).mean(1, keepdims=True),
                       len(val_cols), axis=1)                        # flat 28-day mean
    meta = truth[GROUP_KEYS]

    rows = []
    for name, keys in LEVELS:
        Aa = _aggregate(A, meta, keys)
        wm = wape(Aa, _aggregate(F_model, meta, keys))
        ws = wape(Aa, _aggregate(F_snaive, meta, keys))
        wmn = wape(Aa, _aggregate(F_mean, meta, keys))
        rows.append({
            "level": name,
            "model_wape": round(wm, 4),
            "seasonal_naive_wape": round(ws, 4),
            "mean28_wape": round(wmn, 4),
            "pct_below_snaive": round(100 * (ws - wm) / ws, 1),
            "pct_below_mean28": round(100 * (wmn - wm) / wmn, 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="WAPE across the M5 hierarchy.")
    ap.add_argument("--predictions",
                    default=str(config.PREDICTION_DIR / "baseline_validation.csv"))
    args = ap.parse_args()

    truth = data.load_sales_wide(evaluation=True)
    pred = pd.read_csv(args.predictions)
    table = evaluate(pred, truth)
    print(table.to_string(index=False))
    out = config.OUTPUT_DIR / "wape_by_level.csv"
    table.to_csv(out, index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
