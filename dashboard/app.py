"""Streamlit dashboard tying together the three Phase 1 modules.

Reads only from cached parquet under ``data/processed/`` — never hits
BigQuery from the dashboard process. Run from the project root:

    .venv/Scripts/streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import db_dtypes  # noqa: F401 — register dbdate/dbtime for parquet round-trip
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"

st.set_page_config(
    page_title="Kaspi DS dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Data loaders (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading orders…")
def load_orders() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "orders.parquet")
    df["creation_date"] = pd.to_datetime(df["creation_date"])
    for c in ("total_price", "delivery_cost", "delivery_cost_for_seller"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


@st.cache_data(show_spinner="Loading daily series…")
def load_daily() -> pd.DataFrame:
    p = PROCESSED / "daily_orders.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["day"] = pd.to_datetime(df["day"])
    return df


@st.cache_data(show_spinner="Loading forecast…")
def load_forecast() -> tuple[pd.DataFrame, pd.DataFrame]:
    test = pd.read_parquet(PROCESSED / "forecast_test.parquet") if (PROCESSED / "forecast_test.parquet").exists() else pd.DataFrame()
    future = pd.read_parquet(PROCESSED / "forecast_future.parquet") if (PROCESSED / "forecast_future.parquet").exists() else pd.DataFrame()
    if not test.empty:
        test["day"] = pd.to_datetime(test["day"])
    if not future.empty:
        future["day"] = pd.to_datetime(future["day"])
    return test, future


@st.cache_data(show_spinner="Loading RFM…")
def load_rfm() -> tuple[pd.DataFrame, pd.DataFrame]:
    rfm = pd.read_parquet(PROCESSED / "rfm.parquet") if (PROCESSED / "rfm.parquet").exists() else pd.DataFrame()
    profile = pd.read_parquet(PROCESSED / "rfm_segment_profile.parquet") if (PROCESSED / "rfm_segment_profile.parquet").exists() else pd.DataFrame()
    return rfm, profile


@st.cache_data(show_spinner="Loading cancellation predictions…")
def load_cancellation() -> pd.DataFrame:
    p = PROCESSED / "cancellation_test_predictions.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["creation_date"] = pd.to_datetime(df["creation_date"])
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_int(n: float | int) -> str:
    return f"{int(n):,}".replace(",", " ")


def fmt_money(n: float) -> str:
    if n >= 1e6:
        return f"{n/1e6:.1f}M ₸"
    if n >= 1e3:
        return f"{n/1e3:.0f}K ₸"
    return f"{n:.0f} ₸"


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_overview(orders: pd.DataFrame, daily: pd.DataFrame) -> None:
    st.subheader("Headline numbers")
    completed = orders[orders["status"] == "COMPLETED"]
    cancelled = orders[orders["status"] == "CANCELLED"]
    revenue = completed["total_price"].sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total orders", fmt_int(len(orders)))
    c2.metric("Unique customers", fmt_int(orders["customer_id"].nunique()))
    c3.metric("Completed revenue", fmt_money(revenue))
    c4.metric("Avg order value", fmt_money(completed["total_price"].mean() if len(completed) else 0))
    c5.metric("Cancellation rate", f"{len(cancelled) / max(len(orders), 1):.1%}")

    st.markdown("---")

    if daily.empty:
        st.warning("daily_orders.parquet missing — run `scripts/run_forecast.py`")
        return

    rolled = daily.copy()
    rolled["roll7_orders"] = rolled["n_orders"].rolling(7, min_periods=1).mean()
    rolled["roll7_revenue"] = rolled["revenue"].rolling(7, min_periods=1).mean()
    rolled["cancel_rate"] = (rolled["cancelled"] / rolled["n_orders"].replace(0, np.nan)).fillna(0)
    rolled["roll7_cancel"] = rolled["cancel_rate"].rolling(14, min_periods=1).mean()

    st.subheader("Daily volume (7-day rolling mean)")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=rolled["day"], y=rolled["roll7_orders"], name="orders/day",
                             mode="lines", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=rolled["day"], y=rolled["roll7_revenue"], name="revenue/day, ₸",
                             mode="lines", line=dict(color="#2ca02c")), secondary_y=True)
    fig.update_layout(template="plotly_white", height=380, hovermode="x unified")
    fig.update_yaxes(title_text="orders", secondary_y=False)
    fig.update_yaxes(title_text="revenue, ₸", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cancellation rate (14-day rolling)")
    fig2 = go.Figure(go.Scatter(x=rolled["day"], y=rolled["roll7_cancel"], mode="lines",
                                line=dict(color="#d62728")))
    fig2.update_yaxes(tickformat=".0%")
    fig2.update_layout(template="plotly_white", height=300)
    st.plotly_chart(fig2, use_container_width=True)


def page_forecast(daily: pd.DataFrame) -> None:
    st.subheader("Demand forecast")
    test, future = load_forecast()
    if test.empty or future.empty:
        st.warning("Forecast artefacts missing — run `scripts/run_forecast.py`")
        return

    # Backtest panel
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test["day"], y=test["n_orders"], name="actual",
                             mode="lines", line=dict(color="#222", width=2.5)))
    fig.add_trace(go.Scatter(x=test["day"], y=test["pred_lgbm"], name="LightGBM",
                             mode="lines", line=dict(color="#1f77b4", width=2)))
    fig.add_trace(go.Scatter(x=test["day"], y=test["pred_seasonal_naive"],
                             name="seasonal-naive", mode="lines",
                             line=dict(color="#ff7f0e", width=1.4, dash="dash")))
    fig.update_layout(title=f"Backtest on the last {len(test)} days",
                      template="plotly_white", height=420, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Metrics
    def _metrics(y_true, y_pred):
        err = np.abs(y_true - y_pred)
        mae = err.mean(); rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
        smape = (2 * err / (np.abs(y_true) + np.abs(y_pred) + 1e-6)).mean() * 100
        return {"MAE": mae, "RMSE": rmse, "SMAPE %": smape}

    rows = [
        {"model": "LightGBM",       **_metrics(test["n_orders"], test["pred_lgbm"])},
        {"model": "seasonal-naive", **_metrics(test["n_orders"], test["pred_seasonal_naive"])},
        {"model": "lag-1",          **_metrics(test["n_orders"], test["pred_lag1"])},
    ]
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True)

    # Future
    st.subheader(f"Next {len(future)} days — forecast")
    tail = daily.tail(180) if not daily.empty else pd.DataFrame()
    fig2 = go.Figure()
    if not tail.empty:
        fig2.add_trace(go.Scatter(x=tail["day"], y=tail["n_orders"],
                                  name="last 180 days", mode="lines",
                                  line=dict(color="#222", width=1.5)))
    fig2.add_trace(go.Scatter(x=future["day"], y=future["prediction"],
                              name="forecast", mode="lines",
                              line=dict(color="#ff7f0e", width=2.5)))
    fig2.update_layout(template="plotly_white", height=420, hovermode="x unified")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(f"Mean forecast: {future['prediction'].mean():.0f} orders/day, "
               f"max {future['prediction'].max():.0f}, min {future['prediction'].min():.0f}.")


def page_segments() -> None:
    st.subheader("RFM customer segments")
    rfm, profile = load_rfm()
    if rfm.empty or profile.empty:
        st.warning("RFM artefacts missing — run `scripts/run_rfm.py`")
        return

    p = profile.copy()
    if "segment" not in p.columns:
        st.error("rfm_segment_profile.parquet has no `segment` column")
        return

    cols = st.columns(min(len(p), 4))
    for i, (_, row) in enumerate(p.sort_values("monetary_total", ascending=False).iterrows()):
        c = cols[i % len(cols)]
        c.markdown(f"**{row['segment']}**")
        c.metric("Customers", fmt_int(row["n_customers"]),
                 delta=f"{row['share_customers']:.0%} share")
        c.metric("Avg monetary", fmt_money(row["monetary_mean"]),
                 delta=f"{row['share_revenue']:.0%} of revenue", delta_color="off")
        c.caption(f"R={row['recency_days_mean']:.0f}d  ·  F={row['frequency_mean']:.2f}  ·  "
                  f"cancel rate {row['cancellation_rate']:.0%}")

    st.markdown("---")

    # 3D scatter
    sample = rfm.sample(min(8000, len(rfm)), random_state=42)
    fig = px.scatter_3d(
        sample, x="recency_days", y="frequency", z="monetary",
        color="segment", opacity=0.6, log_y=True, log_z=True,
        title="RFM space (8 000 sample, F/M log-scaled)",
    )
    fig.update_traces(marker=dict(size=2.5))
    fig.update_layout(template="plotly_white", height=560)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Top categories per segment"):
        cat_xtab = (rfm.groupby("segment")["top_category"]
                    .agg(lambda s: ", ".join(s.dropna().value_counts().head(5).index.astype(str))))
        st.dataframe(cat_xtab.reset_index(), hide_index=True, use_container_width=True)

    with st.expander("Top cities per segment"):
        city_xtab = (rfm.dropna(subset=["top_city"])
                     .groupby("segment")["top_city"]
                     .agg(lambda s: ", ".join(s.value_counts().head(5).index.astype(str))))
        st.dataframe(city_xtab.reset_index(), hide_index=True, use_container_width=True)


def page_cancellations(orders: pd.DataFrame) -> None:
    st.subheader("Cancellation analysis")

    rfm, _ = load_rfm()
    from src.models import cancellation as cm

    df = cm.prepare_features(orders, rfm if not rfm.empty else None)

    overall = df["is_cancelled"].mean()
    cancellations = (df["status"] == "CANCELLED").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Cancellation rate", f"{overall:.1%}")
    c2.metric("Cancelled orders", fmt_int(cancellations))
    c3.metric("With reason filled", fmt_int(orders["cancellation_reason"].notna().sum()))

    st.markdown("### Cancellation rate by dimension")
    dim = st.selectbox(
        "Dimension",
        ["delivery_mode", "payment_mode", "segment", "addr_city_top", "dow", "price bucket"],
    )
    if dim == "price bucket":
        tbl = cm.price_bucket(df)
        x_col = "price_bucket"
    else:
        tbl = cm.cancel_rate_by(df, dim, min_n=200).head(20)
        x_col = dim

    fig = go.Figure(go.Bar(x=tbl[x_col].astype(str), y=tbl["rate"],
                           hovertext=tbl["n"],
                           hovertemplate="%{x}: %{y:.1%}<br>n=%{hovertext}"))
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(template="plotly_white", height=420,
                      title=f"Cancellation rate by {dim}")
    st.plotly_chart(fig, use_container_width=True)

    pred_df = load_cancellation()
    if not pred_df.empty:
        st.markdown("### Classifier — held-out test set")
        from sklearn.metrics import (
            average_precision_score, classification_report, roc_auc_score,
        )
        roc = roc_auc_score(pred_df["is_cancelled"], pred_df["proba"])
        pr = average_precision_score(pred_df["is_cancelled"], pred_df["proba"])
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC", f"{roc:.3f}")
        c2.metric("PR-AUC", f"{pr:.3f}")
        c3.metric("Test rows", fmt_int(len(pred_df)))

        st.text(classification_report(pred_df["is_cancelled"], pred_df["pred"],
                                      target_names=["completed_or_other", "cancelled"],
                                      zero_division=0))


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("Kaspi e-commerce — DS dashboard")
    st.caption("Phase 1: demand forecast · RFM segmentation · cancellation analysis. "
               "Reads cached parquet only — no live BigQuery calls.")

    orders = load_orders()
    daily = load_daily()

    tabs = st.tabs(["Overview", "Forecast", "Segments", "Cancellations"])
    with tabs[0]:
        page_overview(orders, daily)
    with tabs[1]:
        page_forecast(daily)
    with tabs[2]:
        page_segments()
    with tabs[3]:
        page_cancellations(orders)


if __name__ == "__main__":
    main()
