"""Cancellation EDA + classifier end-to-end.

Outputs:
    data/processed/cancellation_test_predictions.parquet
    reports/figures/cancel_rate_by_dimension.html  (multi-panel EDA)
    reports/figures/cancel_confusion.html
    reports/figures/cancel_feature_importance.html
    reports/figures/cancel_shap.html
    reports/private/phase1_cancellation.md
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src import etl  # noqa: E402
from src.models import cancellation as cm  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("run_cancellation")

PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REPORT_DIR = PROJECT_ROOT / "reports" / "private"


def _save(fig: go.Figure, name: str) -> Path:
    p = FIG_DIR / f"{name}.html"
    fig.write_html(p, include_plotlyjs="cdn", full_html=True)
    return p


def _plot_eda(df: pd.DataFrame) -> Path:
    panels = {
        "Delivery mode":   cm.cancel_rate_by(df, "delivery_mode", min_n=200),
        "Payment mode":    cm.cancel_rate_by(df, "payment_mode", min_n=200),
        "Day of week":     cm.cancel_rate_by(df, "dow", min_n=500),
        "Customer segment": cm.cancel_rate_by(df, "segment", min_n=200),
        "Price bucket":    cm.price_bucket(df),
        "Top cities":      cm.cancel_rate_by(df, "addr_city_top", min_n=300).head(15),
    }
    fig = make_subplots(rows=3, cols=2, subplot_titles=list(panels.keys()),
                        vertical_spacing=0.12, horizontal_spacing=0.10)
    positions = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)]
    for (title, sub), (r, c) in zip(panels.items(), positions):
        x = sub[sub.columns[0]].astype(str)
        fig.add_trace(go.Bar(x=x, y=sub["rate"], hovertext=sub["n"],
                             hovertemplate="%{x}: %{y:.1%} cancel<br>n=%{hovertext}"),
                      row=r, col=c)
        fig.update_yaxes(tickformat=".0%", row=r, col=c)
    fig.update_layout(title="Cancellation rate by dimension",
                      template="plotly_white", height=900, showlegend=False)
    return _save(fig, "cancel_rate_by_dimension")


def _plot_confusion(cm_arr: np.ndarray) -> Path:
    labels = ["completed_or_other", "cancelled"]
    z = cm_arr
    text = [[str(v) for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, text=text, texttemplate="%{text}",
                               colorscale="Blues", showscale=False))
    fig.update_layout(title="Confusion matrix (test set)",
                      xaxis_title="predicted", yaxis_title="actual",
                      template="plotly_white", height=400)
    return _save(fig, "cancel_confusion")


def _plot_importance(imp: pd.DataFrame) -> Path:
    imp = imp.sort_values("importance", ascending=True).tail(20)
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h",
                           marker_color="#1f77b4"))
    fig.update_layout(title="LightGBM feature importance (gain)",
                      template="plotly_white",
                      height=max(380, 22 * len(imp)),
                      margin=dict(l=160))
    return _save(fig, "cancel_feature_importance")


def _plot_shap(shap_df: pd.DataFrame) -> Path:
    s = shap_df.sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(go.Bar(x=s["mean_abs_shap"], y=s["feature"], orientation="h",
                           marker_color="#ff7f0e"))
    fig.update_layout(title="Mean absolute SHAP value per feature",
                      template="plotly_white",
                      height=max(380, 22 * len(s)),
                      margin=dict(l=160))
    return _save(fig, "cancel_shap")


def _write_report(model: cm.CancellationModel, eda_tables: dict[str, pd.DataFrame],
                  imp: pd.DataFrame, shap_df: pd.DataFrame | None) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = []
    md.append("# Phase 1 — Cancellation analysis\n")
    md.append("Binary classifier: `is_cancelled = (status == \"CANCELLED\")`. "
              "Positive class share in test: "
              f"{model.metrics['positive_rate_test']:.1%}.\n")

    md.append("## Backtest metrics (chronological 80/20 split)\n")
    metrics_df = pd.DataFrame([model.metrics]).round(3)
    md.append(metrics_df.to_markdown(index=False))
    md.append("")

    md.append("## Confusion matrix\n")
    md.append("```\n" + model.report_text + "```\n")

    md.append("## Cancellation rate by dimension (descriptive)\n")
    for name, tbl in eda_tables.items():
        md.append(f"### {name}\n")
        view = tbl.copy()
        view["rate"] = (100 * view["rate"]).round(1).astype(str) + "%"
        md.append(view.to_markdown(index=False))
        md.append("")

    md.append("## LightGBM feature importance (top 15)\n")
    md.append(imp.head(15).to_markdown(index=False))
    md.append("")

    if shap_df is not None:
        md.append("## SHAP — mean absolute value per feature\n")
        md.append(shap_df.head(15).round(3).to_markdown(index=False))
        md.append("")

    md.append("## Figures\n")
    md.append("- [cancel_rate_by_dimension.html](../figures/cancel_rate_by_dimension.html)")
    md.append("- [cancel_confusion.html](../figures/cancel_confusion.html)")
    md.append("- [cancel_feature_importance.html](../figures/cancel_feature_importance.html)")
    if shap_df is not None:
        md.append("- [cancel_shap.html](../figures/cancel_shap.html)")
    md.append("")

    path = REPORT_DIR / "phase1_cancellation.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    log.info("Loading orders + cached RFM (if exists)")
    orders = etl.load_orders()
    rfm_path = PROCESSED / "rfm.parquet"
    rfm = pd.read_parquet(rfm_path) if rfm_path.exists() else None
    if rfm is None:
        log.warning("rfm.parquet not found — proceeding without segment feature")

    log.info("Preparing features")
    df = cm.prepare_features(orders, rfm)
    print("Cancellation rate overall:", f"{df['is_cancelled'].mean():.3%}")
    print(f"Feature matrix: {df[cm.ALL_FEATURES].shape}")

    log.info("Training classifier")
    result = cm.train_classifier(df)

    log.info("Saving test predictions")
    pred_df = pd.DataFrame({
        "order_id": df.iloc[result.test_index]["order_id"].values,
        "creation_date": df.iloc[result.test_index]["creation_date"].values,
        "is_cancelled": result.y_test.values,
        "proba": result.y_proba,
        "pred": result.y_pred,
    })
    pred_df.to_parquet(PROCESSED / "cancellation_test_predictions.parquet", index=False)

    log.info("Computing descriptive cancellation rates")
    eda = {
        "Delivery mode":     cm.cancel_rate_by(df, "delivery_mode", min_n=200),
        "Payment mode":      cm.cancel_rate_by(df, "payment_mode", min_n=200),
        "Day of week":       cm.cancel_rate_by(df, "dow", min_n=500),
        "Customer segment":  cm.cancel_rate_by(df, "segment", min_n=200),
        "Price bucket":      cm.price_bucket(df),
        "Top cities":        cm.cancel_rate_by(df, "addr_city_top", min_n=300).head(15),
    }

    log.info("Rendering plots")
    _plot_eda(df)
    _plot_confusion(result.confusion)
    imp = cm.feature_importance(result.model, result.feature_cols)
    _plot_importance(imp)

    shap_df: pd.DataFrame | None = None
    try:
        log.info("Computing SHAP on a 2 000-row sample")
        sample_idx = df.iloc[result.test_index].sample(min(2000, len(result.test_index)),
                                                       random_state=42).index
        X_sample = df.loc[sample_idx, result.feature_cols]
        shap_df = cm.shap_mean_abs(result.model, X_sample)
        _plot_shap(shap_df)
    except Exception as e:  # noqa: BLE001
        log.warning("SHAP failed (%s) — falling back to LightGBM importance only", e)

    rep = _write_report(result, eda, imp, shap_df)
    log.info("Wrote %s", rep)

    print("\n=== Metrics ===")
    print(pd.DataFrame([result.metrics]).T.to_string())
    print("\n=== Top 10 features by importance ===")
    print(imp.head(10).to_string(index=False))
    if shap_df is not None:
        print("\n=== Top 10 features by mean |SHAP| ===")
        print(shap_df.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
