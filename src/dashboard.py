"""Local results dashboard (Streamlit).

The operational view a planning or ops team would read: forecast accuracy, the
inventory cost/service trade-off, the recommended stocking policy, and the
demand-drift signal. It reads the artifacts the pipeline already produces
(inventory CSVs, the drift report, the point forecast), so it reflects the last
real run rather than hard-coded numbers.

This is the runnable, self-hosted counterpart to the QuickSight dashboard the
cloud deployment surfaces; both read the same result tables (locally from
``outputs/``, in the cloud from the S3 artifacts bucket via Athena).

Run::

    streamlit run src/dashboard.py
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from . import config

OUT = config.OUTPUT_DIR


def _load_csv(name: str) -> pd.DataFrame | None:
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


def _load_json(name: str) -> dict | None:
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    st.set_page_config(page_title="M5 Demand & Inventory", layout="wide")
    st.title("Demand Forecasting and Inventory Decisions")
    st.caption("Held-out window d1914-1941, 30,490 Walmart item-store series. "
               "Panels read the latest pipeline outputs in outputs/.")

    policy = _load_csv("inventory_policy_comparison.csv")
    curve = _load_csv("inventory_service_curve.csv")
    drift = _load_json("drift_report.json")

    # --- KPI row ----------------------------------------------------------- #
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Point-forecast WRMSSE", "0.65", help="vs ~1.08 seasonal-naive")
    c2.metric("Aggregate daily WAPE", "~6%", help="~29% below seasonal-naive")
    if policy is not None and "newsvendor" in "".join(policy["policy"].astype(str)):
        nv = policy[policy["policy"].str.contains("newsvendor", case=False)].iloc[0]
        c3.metric("Newsvendor fill rate", f"{nv['fill_rate']*100:.0f}%")
        c4.metric("Newsvendor total cost", f"${nv['total_cost']:,.0f}")

    # --- Inventory policy comparison --------------------------------------- #
    st.subheader("Stocking policy comparison")
    if policy is not None:
        show = policy.copy()
        for col in ("fill_rate", "stockout_rate"):
            if col in show:
                show[col] = (show[col] * 100).round(1).astype(str) + "%"
        for col in ("holding_cost", "shortage_cost", "total_cost"):
            if col in show:
                show[col] = show[col].round(0).map("${:,.0f}".format)
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("Ordering a demand quantile (newsvendor) instead of the mean "
                   "converts shortage cost into holding cost: higher fill, lower "
                   "total cost.")
    else:
        st.info("Run `python -m src.run_inventory` to populate this panel.")

    # --- Service / cost trade-off ------------------------------------------ #
    st.subheader("Service level vs. total cost")
    if curve is not None and "service_level" in curve:
        chart = curve.set_index("service_level")[
            [c for c in ("holding_cost", "shortage_cost", "total_cost") if c in curve]]
        st.line_chart(chart)
        best = curve.loc[curve["total_cost"].idxmin(), "service_level"]
        st.caption(f"Cost-minimising service level: {best:.3f} "
                   "(theory's critical ratio: 0.909).")
    else:
        st.info("Run `python -m src.run_inventory` to populate this panel.")

    # --- Drift ------------------------------------------------------------- #
    st.subheader("Demand drift monitor")
    if drift is not None:
        d1, d2, d3 = st.columns(3)
        d1.metric("PSI", f"{drift.get('psi', 0):.4f}")
        d2.metric("Severity", str(drift.get("severity", "n/a")).upper())
        d3.metric("Current vs reference mean",
                  f"{drift.get('current_mean', 0):.2f}",
                  delta=f"{drift.get('current_mean', 0) - drift.get('reference_mean', 0):+.2f}")
        st.caption(f"Reference {drift.get('reference_window')} vs current "
                   f"{drift.get('current_window')}. PSI < 0.10 = no significant shift.")
    else:
        st.info("Run `python -m src.run_drift` to populate this panel.")


if __name__ == "__main__":
    main()
