"""Drift-monitoring stage: has the demand distribution shifted?

Runs after the forecast/decision stages. It compares the most recent realised
demand against an earlier reference window using the Population Stability Index
(:mod:`src.drift`) and writes a small report. By default it only reports (a
scheduled batch should not fail because the world changed); ``--fail-on-drift``
makes significant drift a non-zero exit so an orchestrator can alert or trigger a
retrain.

Run::

    python -m src.run_drift --mode validation
    python -m src.run_drift --mode validation --fail-on-drift
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import config, data, drift


def _window_values(sales: pd.DataFrame, first_day: int, last_day: int) -> np.ndarray:
    """Flatten daily unit sales over ``[first_day, last_day]`` across all series."""
    cols = [f"d_{d}" for d in range(first_day, last_day + 1)]
    return sales[cols].to_numpy(dtype=float).ravel()


def main() -> None:
    ap = argparse.ArgumentParser(description="Demand-drift monitoring (PSI).")
    ap.add_argument("--mode", choices=["validation", "evaluation"],
                    default="validation")
    ap.add_argument("--fail-on-drift", action="store_true",
                    help="Exit non-zero when drift is significant (PSI >= 0.25).")
    args = ap.parse_args()

    sales = data.load_sales_wide(evaluation=True)

    # Reference: the 28 days before the forecast window. Current: the forecast
    # window's realised demand. In evaluation mode the current window (d1942+) is
    # not in the file, so we monitor the most recent labelled window instead.
    h = config.HORIZON
    current_last = config.LAST_TRAIN_DAY_EVALUATION           # d_1941
    current_first = current_last - h + 1                      # d_1914
    ref_last = current_first - 1                              # d_1913
    ref_first = ref_last - h + 1                              # d_1886

    reference = _window_values(sales, ref_first, ref_last)
    current = _window_values(sales, current_first, current_last)

    value = drift.psi(reference, current)
    severity = drift.classify(value)

    report = {
        "metric": "psi",
        "reference_window": f"d_{ref_first}..d_{ref_last}",
        "current_window": f"d_{current_first}..d_{current_last}",
        "psi": round(value, 4),
        "severity": severity,
        "reference_mean": round(float(np.nanmean(reference)), 4),
        "current_mean": round(float(np.nanmean(current)), 4),
    }

    out = config.OUTPUT_DIR / "drift_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Demand drift report:")
    for k, v in report.items():
        print(f"  {k:18s} {v}")
    print(f"  saved -> {out}")

    if severity == "significant":
        msg = f"SIGNIFICANT demand drift (PSI={value:.3f}); consider retraining."
        if args.fail_on_drift:
            print(f"\n{msg}", file=sys.stderr)
            raise SystemExit(3)
        print(f"\nWARNING: {msg}")


if __name__ == "__main__":
    main()
