"""Train and evaluate the demand-forecast module.

Outputs:
    data/processed/daily_orders.parquet       — clean daily series used for training
    data/processed/forecast_test.parquet      — held-out test with predictions
    data/processed/forecast_future.parquet    — 30-day-ahead forecast
    reports/figures/forecast_backtest.svg     — actual vs predictions on test
    reports/figures/forecast_future.svg       — history + 30-day forecast
    reports/figures/forecast_importance.svg   — LightGBM feature importance
    reports/private/phase1_forecast.md        — narrative summary + metrics
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Windows App Control / WDAC on this machine blocks matplotlib's compiled
# _backend_agg DLL (and the SVG backend imports it transitively). Plotly
# emits interactive HTML directly — no DLL needed — and reuses the same
# figures in the Streamlit dashboard later.
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from src import etl  # noqa: E402
from src.models import forecast as fc  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("run_forecast")

PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REPORT_DIR = PROJECT_ROOT / "reports" / "private"
TEST_HORIZON = 30
FUTURE_HORIZON = 30
SKIP_WARMUP = 60  # first N days of low/sparse activity


def _save_daily(orders: pd.DataFrame) -> pd.DataFrame:
    daily = etl.build_daily_orders(orders)
    # Drop the current (partial) day so it doesn't bias training/forecast.
    today = pd.Timestamp.today().normalize()
    n_before = len(daily)
    daily = daily[daily["day"] < today].reset_index(drop=True)
    if len(daily) < n_before:
        log.info("Dropped %d trailing partial day(s).", n_before - len(daily))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(PROCESSED / "daily_orders.parquet", index=False)
    return daily


def _save_html(fig: go.Figure, name: str) -> Path:
    path = FIG_DIR / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path


def _plot_backtest(test: pd.DataFrame, day_col: str = "day") -> Path:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test[day_col], y=test["n_orders"],
                             name="actual", mode="lines",
                             line=dict(color="#222", width=2.5)))
    fig.add_trace(go.Scatter(x=test[day_col], y=test["pred_lgbm"],
                             name="LightGBM", mode="lines",
                             line=dict(color="#1f77b4", width=2)))
    fig.add_trace(go.Scatter(x=test[day_col], y=test["pred_seasonal_naive"],
                             name="seasonal-naive (7d)", mode="lines",
                             line=dict(color="#ff7f0e", width=1.5, dash="dash")))
    fig.add_trace(go.Scatter(x=test[day_col], y=test["pred_lag1"],
                             name="lag-1", mode="lines",
                             line=dict(color="#2ca02c", width=1.2, dash="dot")))
    fig.update_layout(
        title=f"Backtest on the last {len(test)} days",
        xaxis_title="day", yaxis_title="orders",
        template="plotly_white", height=460, hovermode="x unified",
    )
    return _save_html(fig, "forecast_backtest")


def _plot_future(daily: pd.DataFrame, future: pd.DataFrame) -> Path:
    tail = daily.tail(180)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tail["day"], y=tail["n_orders"],
                             name="historical (last 180 days)", mode="lines",
                             line=dict(color="#222", width=1.6)))
    fig.add_trace(go.Scatter(x=future["day"], y=future["prediction"],
                             name=f"forecast (+{len(future)}d)", mode="lines",
                             line=dict(color="#ff7f0e", width=2.5)))
    fig.add_vline(x=daily["day"].max(), line=dict(color="grey", dash="dot"))
    fig.update_layout(
        title="Daily orders — last 180 days + 30-day forecast",
        xaxis_title="day", yaxis_title="orders",
        template="plotly_white", height=480, hovermode="x unified",
    )
    return _save_html(fig, "forecast_future")


def _plot_importance(model, feature_cols: list[str]) -> Path:
    imp = (pd.DataFrame({"feature": feature_cols, "importance": model.feature_importances_})
           .sort_values("importance", ascending=True))
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h",
                           marker_color="#1f77b4"))
    fig.update_layout(
        title="LightGBM feature importance (gain)",
        xaxis_title="importance", yaxis_title="",
        template="plotly_white", height=max(400, 22 * len(feature_cols)),
        margin=dict(l=140),
    )
    return _save_html(fig, "forecast_importance")


def _write_report(metrics: dict, train_size: int, test_size: int, future_size: int) -> Path:
    rows = [{"model": k, **v} for k, v in metrics.items()]
    metrics_df = pd.DataFrame(rows).round(2)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = []
    md.append("# Phase 1 — Demand forecast results\n")
    md.append(f"- Train set: {train_size} days; held-out test: {test_size} days; future horizon: {future_size} days\n")
    md.append("## Backtest metrics\n")
    md.append(metrics_df.to_markdown(index=False))
    md.append("")
    md.append("## Figures\n")
    md.append("- [forecast_backtest.html](../figures/forecast_backtest.html)")
    md.append("- [forecast_future.html](../figures/forecast_future.html)")
    md.append("- [forecast_importance.html](../figures/forecast_importance.html)\n")
    path = REPORT_DIR / "phase1_forecast.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Loading orders (cached)")
    orders = etl.load_orders()
    log.info("Building daily series")
    daily = _save_daily(orders)
    log.info("Daily series: %d days, %.1f orders/day mean", len(daily), daily["n_orders"].mean())

    log.info("Engineering features")
    feats = fc.make_features(daily, target_col="n_orders", day_col="day")

    log.info("Training LightGBM + computing baselines")
    result = fc.train_lightgbm(
        feats, target_col="n_orders",
        test_horizon=TEST_HORIZON, skip_warmup_days=SKIP_WARMUP,
    )

    # Save artefacts
    result.test.to_parquet(PROCESSED / "forecast_test.parquet", index=False)
    log.info("Backtest:\n%s", pd.DataFrame(result.metrics).T.to_string())

    log.info("Recursive forward forecast: +%d days", FUTURE_HORIZON)
    future = fc.recursive_forecast(result, daily, FUTURE_HORIZON,
                                   target_col="n_orders", day_col="day")
    future.to_parquet(PROCESSED / "forecast_future.parquet", index=False)
    print("\n=== Future forecast (head) ===")
    print(future.head(10).to_string(index=False))

    log.info("Rendering plots")
    p1 = _plot_backtest(result.test)
    p2 = _plot_future(daily, future)
    p3 = _plot_importance(result.model, result.feature_cols)

    rep = _write_report(result.metrics, len(result.train), len(result.test), len(future))
    log.info("Wrote: %s | %s | %s | %s", p1.name, p2.name, p3.name, rep.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
