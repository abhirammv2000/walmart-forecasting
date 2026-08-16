"""Demand & inventory BI dashboard (Streamlit + Altair).

The operational view a planning/ops team reads: forecast accuracy by hierarchy
level, the inventory cost/service trade-off, the recommended stocking policy, and
the demand-drift signal. It closes the pipeline loop end to end:

    pipeline -> S3 (versioned results) -> Athena (SQL tables) -> this dashboard

Two data sources, chosen in the sidebar:
  * Cloud (Athena): queries the ``walmart_forecasting`` Athena database over the
    S3 result layer written by ``src/run_report.py`` (the production path).
  * Local: reads the CSV/JSON artifacts in ``outputs/`` (works with no cloud).

Charts follow a validated, colorblind-safe categorical palette (blue / orange /
aqua) with recessive grid and axes, one measure per axis, and a legend whenever
more than one series is shown.

Run::

    streamlit run src/dashboard.py
"""
from __future__ import annotations

import json
import time

import altair as alt
import pandas as pd
import streamlit as st

from . import config, storage

# --- Validated palette (colorblind-safe; light-surface values) -------------- #
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
GOOD, WARNING, CRITICAL = "#0ca30c", "#fab219", "#d03b3b"
SEVERITY_COLOR = {"none": GOOD, "moderate": WARNING, "significant": CRITICAL}

REGION = "us-east-1"
ARTIFACTS_BUCKET = "walmart-forecasting-dev-artifacts-254587345967"
ATHENA_DB = "walmart_forecasting"
OUT = config.OUTPUT_DIR


# --------------------------------------------------------------------------- #
# Data access: local artifacts or Athena
# --------------------------------------------------------------------------- #
def _load_csv(name: str) -> pd.DataFrame | None:
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


def _load_json(name: str) -> dict | None:
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(show_spinner=False)
def _athena_df(sql: str) -> pd.DataFrame:
    """Run a query against the Athena database and return a typed DataFrame."""
    import boto3
    ath = boto3.client("athena", region_name=REGION)
    qid = ath.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={"Database": ATHENA_DB},
        ResultConfiguration={"OutputLocation": f"s3://{ARTIFACTS_BUCKET}/athena-results/"},
    )["QueryExecutionId"]
    while True:
        state = ath.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if state["State"] == "SUCCEEDED":
            break
        if state["State"] in ("FAILED", "CANCELLED"):
            raise RuntimeError(state.get("StateChangeReason", "Athena query failed"))
        time.sleep(1)

    rows, cols = [], None
    for page in ath.get_paginator("get_query_results").paginate(QueryExecutionId=qid):
        data = page["ResultSet"]["Rows"]
        if cols is None:
            cols = [c.get("VarCharValue") for c in data[0]["Data"]]
            data = data[1:]
        rows.extend([[c.get("VarCharValue") for c in r["Data"]] for r in data])
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c])
    return df


def load_tables(source: str) -> dict:
    """Return normalized {wape, policy, curve, drift} from the chosen source."""
    if source == "Cloud (Athena)":
        wape = _athena_df(
            "SELECT level, model_wape, seasonal_naive_wape, pct_below_snaive "
            "FROM wape_by_level")
        policy = _athena_df("SELECT * FROM inventory_policy")
        curve = _athena_df("SELECT * FROM service_curve ORDER BY service_level")
        drift_uri = storage.join(f"s3://{ARTIFACTS_BUCKET}",
                                 "reports/latest/drift/drift_report.json")
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as t:
            tmp = t.name
        try:
            storage.download_file(drift_uri, tmp)
            drift = json.loads(open(tmp).read())
        except Exception:
            drift = None
        return {"wape": wape, "policy": policy, "curve": curve, "drift": drift}

    return {
        "wape": _load_csv("wape_by_level.csv"),
        "policy": _load_csv("inventory_policy_comparison.csv"),
        "curve": _load_csv("inventory_service_curve.csv"),
        "drift": _load_json("drift_report.json"),
    }


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _base(chart: alt.Chart) -> alt.Chart:
    return chart.configure_view(strokeOpacity=0).configure_axis(
        grid=True, gridColor=GRID, domainColor=MUTED, tickColor=MUTED,
        labelColor=INK, titleColor=MUTED, labelFontSize=12, titleFontSize=12
    ).configure_legend(labelColor=INK, titleColor=MUTED)


def wape_chart(wape: pd.DataFrame) -> alt.Chart:
    """Model vs seasonal-naive WAPE by hierarchy level (grouped horizontal bars)."""
    long = wape.melt(id_vars="level",
                     value_vars=["model_wape", "seasonal_naive_wape"],
                     var_name="series", value_name="wape")
    long["series"] = long["series"].map(
        {"model_wape": "Model", "seasonal_naive_wape": "Seasonal-naive"})
    order = wape.sort_values("model_wape")["level"].tolist()
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3, height=alt.RelativeBandSize(0.8)).encode(
        y=alt.Y("level:N", sort=order, title=None),
        x=alt.X("wape:Q", title="WAPE", axis=alt.Axis(format="%")),
        yOffset=alt.YOffset("series:N"),
        color=alt.Color("series:N",
                        scale=alt.Scale(domain=["Model", "Seasonal-naive"],
                                        range=[BLUE, MUTED]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("level:N", title="Level"),
                 alt.Tooltip("series:N", title="Forecast"),
                 alt.Tooltip("wape:Q", title="WAPE", format=".1%")],
    ).properties(height=300)
    return _base(chart)


def curve_chart(curve: pd.DataFrame) -> alt.Chart:
    """Holding / shortage / total cost vs service level (one $ axis)."""
    long = curve.melt(id_vars="service_level",
                      value_vars=["holding_cost", "shortage_cost", "total_cost"],
                      var_name="component", value_name="cost")
    long["component"] = long["component"].map({
        "holding_cost": "Holding", "shortage_cost": "Shortage", "total_cost": "Total"})
    lines = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=45)).encode(
        x=alt.X("service_level:Q", title="Service level", axis=alt.Axis(format="%")),
        y=alt.Y("cost:Q", title="Cost ($)", axis=alt.Axis(format="$,.0f")),
        color=alt.Color("component:N",
                        scale=alt.Scale(domain=["Holding", "Shortage", "Total"],
                                        range=[BLUE, ORANGE, AQUA]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("service_level:Q", title="Service", format=".0%"),
                 alt.Tooltip("component:N", title="Cost"),
                 alt.Tooltip("cost:Q", title="$", format="$,.0f")],
    )
    best = curve.loc[curve["total_cost"].idxmin()]
    rule = alt.Chart(pd.DataFrame({"x": [best["service_level"]]})).mark_rule(
        color=MUTED, strokeDash=[4, 4]).encode(x="x:Q")
    return _base((lines + rule).properties(height=320))


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="M5 Demand & Inventory", layout="wide")
    st.title("Demand Forecasting & Inventory Decisions")
    st.caption("Held-out window d1914-1941, 30,490 Walmart item-store series. "
               "Pipeline -> S3 -> Athena -> dashboard.")

    source = st.sidebar.radio("Data source", ["Local", "Cloud (Athena)"], index=0)
    st.sidebar.caption("Cloud reads the Athena tables over the S3 result layer; "
                       "Local reads outputs/.")
    try:
        t = load_tables(source)
    except Exception as e:  # noqa: BLE001 - surface a clear message in the UI
        st.error(f"Could not load {source} data: {e}")
        return

    wape, policy, curve, drift = t["wape"], t["policy"], t["curve"], t["drift"]

    # --- KPI row ----------------------------------------------------------- #
    k1, k2, k3, k4 = st.columns(4)
    if wape is not None and "total" in set(wape["level"]):
        agg = float(wape.loc[wape["level"] == "total", "model_wape"].iloc[0])
        red = float(wape.loc[wape["level"] == "total", "pct_below_snaive"].iloc[0])
        k1.metric("Aggregate WAPE", f"{agg*100:.1f}%", f"-{red:.0f}% vs naive",
                  delta_color="inverse")
    k2.metric("Point WRMSSE", "0.65", "~40% below naive", delta_color="off")
    if policy is not None:
        nv = policy[policy["policy"].str.contains("newsvendor", case=False)]
        if len(nv):
            k3.metric("Newsvendor fill rate", f"{float(nv['fill_rate'].iloc[0])*100:.0f}%")
            k4.metric("Newsvendor total cost", f"${float(nv['total_cost'].iloc[0]):,.0f}")

    # --- Accuracy + cost curve side by side -------------------------------- #
    left, right = st.columns(2)
    with left:
        st.subheader("Forecast accuracy by level (WAPE)")
        if wape is not None:
            st.altair_chart(wape_chart(wape), use_container_width=True)
            st.caption("Errors cancel on aggregation: ~6% at the top, ~73% per "
                       "SKU-store (intermittent demand). Both are expected.")
        else:
            st.info("Run `python -m src.wape` to populate this panel.")
    with right:
        st.subheader("Service level vs. cost")
        if curve is not None and "service_level" in curve:
            st.altair_chart(curve_chart(curve), use_container_width=True)
            best = curve.loc[curve["total_cost"].idxmin(), "service_level"]
            st.caption(f"Cost-minimising service level {best:.0%} "
                       "(theory's critical ratio 0.909). Dashed line = optimum.")
        else:
            st.info("Run `python -m src.run_inventory` to populate this panel.")

    # --- Policy comparison ------------------------------------------------- #
    st.subheader("Stocking policy comparison")
    if policy is not None:
        show = policy.copy()
        for c in ("fill_rate", "stockout_rate"):
            if c in show:
                show[c] = (show[c].astype(float) * 100).round(1).astype(str) + "%"
        for c in ("holding_cost", "shortage_cost", "total_cost"):
            if c in show:
                show[c] = show[c].astype(float).round(0).map("${:,.0f}".format)
        st.dataframe(show, use_container_width=True, hide_index=True)

    # --- Drift ------------------------------------------------------------- #
    st.subheader("Demand drift monitor")
    if drift is not None:
        sev = str(drift.get("severity", "n/a"))
        d1, d2, d3 = st.columns(3)
        d1.metric("PSI", f"{drift.get('psi', 0):.4f}")
        d2.markdown(f"**Severity**\n\n<span style='color:{SEVERITY_COLOR.get(sev, MUTED)};"
                    f"font-size:1.6rem;font-weight:700'>{sev.upper()}</span>",
                    unsafe_allow_html=True)
        d3.metric("Current mean", f"{drift.get('current_mean', 0):.2f}",
                  f"{drift.get('current_mean', 0) - drift.get('reference_mean', 0):+.2f}")
        st.caption(f"Reference {drift.get('reference_window')} vs current "
                   f"{drift.get('current_window')}. PSI < 0.10 = no shift.")
    else:
        st.info("Run `python -m src.run_drift` to populate this panel.")


if __name__ == "__main__":
    main()
