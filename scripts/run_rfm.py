"""Run the RFM + K-means segmentation end-to-end.

Outputs:
    data/processed/rfm.parquet                  — per-customer RFM + segment
    data/processed/rfm_segment_profile.parquet  — per-segment summary
    reports/figures/rfm_k_search.html           — elbow + silhouette
    reports/figures/rfm_segments_3d.html        — RFM scatter coloured by segment
    reports/figures/rfm_segment_profile.html    — bar chart per segment
    reports/private/phase1_rfm.md               — narrative summary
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
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src import etl  # noqa: E402
from src.models import rfm as rfm_mod  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("run_rfm")

PROCESSED = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REPORT_DIR = PROJECT_ROOT / "reports" / "private"


def _save(fig: go.Figure, name: str) -> Path:
    p = FIG_DIR / f"{name}.html"
    fig.write_html(p, include_plotlyjs="cdn", full_html=True)
    return p


def _plot_k_search(df: pd.DataFrame) -> Path:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["k"], y=df["inertia"], name="inertia (lower → tighter)",
                             mode="lines+markers", line=dict(color="#1f77b4")), secondary_y=False)
    fig.add_trace(go.Scatter(x=df["k"], y=df["silhouette"], name="silhouette (higher → better)",
                             mode="lines+markers", line=dict(color="#ff7f0e")), secondary_y=True)
    fig.update_layout(title="K-means: elbow + silhouette over k",
                      xaxis_title="k", template="plotly_white", height=420)
    fig.update_yaxes(title_text="inertia", secondary_y=False)
    fig.update_yaxes(title_text="silhouette", secondary_y=True)
    return _save(fig, "rfm_k_search")


def _plot_segments_3d(rfm: pd.DataFrame) -> Path:
    sample = rfm.sample(min(8000, len(rfm)), random_state=42)
    fig = px.scatter_3d(
        sample,
        x="recency_days", y="frequency", z="monetary",
        color="segment",
        opacity=0.6,
        log_y=True, log_z=True,
        title="RFM space — coloured by segment (8k sample, F/M log-scaled)",
    )
    fig.update_traces(marker=dict(size=2.5))
    fig.update_layout(template="plotly_white", height=620)
    return _save(fig, "rfm_segments_3d")


def _plot_segment_profile(profile: pd.DataFrame) -> Path:
    p = profile.reset_index().sort_values("monetary_mean", ascending=False)
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Customers per segment", "Avg monetary per segment (₸)",
        "Recency mean (days, lower = recent)", "Cancellation rate"))
    fig.add_trace(go.Bar(x=p["segment"], y=p["n_customers"]), row=1, col=1)
    fig.add_trace(go.Bar(x=p["segment"], y=p["monetary_mean"]), row=1, col=2)
    fig.add_trace(go.Bar(x=p["segment"], y=p["recency_days_mean"]), row=2, col=1)
    fig.add_trace(go.Bar(x=p["segment"], y=p["cancellation_rate"]), row=2, col=2)
    fig.update_layout(title="Segment profile", template="plotly_white",
                      showlegend=False, height=620)
    return _save(fig, "rfm_segment_profile")


def _write_report(result: rfm_mod.RFMClusterResult) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = []
    md.append("# Phase 1 — RFM segmentation\n")
    md.append(f"Total customers: {len(result.rfm):,}.  k = {result.kmeans.n_clusters}, "
              f"chosen by max silhouette in {list(result.k_search['k'].tolist())}.\n")

    md.append("## k-search\n")
    md.append(result.k_search.round(3).to_markdown(index=False))
    md.append("")

    md.append("## Segment profile\n")
    p = result.segment_profile.reset_index().rename(columns={"cluster": "cluster_id"})
    cols = ["segment", "cluster_id", "n_customers", "share_customers",
            "recency_days_mean", "frequency_mean", "monetary_mean",
            "monetary_total", "share_revenue", "cancellation_rate"]
    md.append(
        p[cols].assign(
            share_customers=lambda d: (100 * d["share_customers"]).round(1).astype(str) + "%",
            share_revenue=lambda d: (100 * d["share_revenue"]).round(1).astype(str) + "%",
            cancellation_rate=lambda d: (100 * d["cancellation_rate"]).round(1).astype(str) + "%",
            recency_days_mean=lambda d: d["recency_days_mean"].round(0),
            frequency_mean=lambda d: d["frequency_mean"].round(2),
            monetary_mean=lambda d: d["monetary_mean"].round(0),
            monetary_total=lambda d: d["monetary_total"].round(0),
        ).to_markdown(index=False)
    )
    md.append("")

    md.append("## Top categories per segment\n")
    cat_xtab = (result.rfm.groupby("segment")["top_category"]
                .agg(lambda s: ", ".join(s.value_counts().head(3).index.astype(str))))
    md.append(cat_xtab.reset_index().to_markdown(index=False))
    md.append("")

    md.append("## Top cities per segment\n")
    city_xtab = (result.rfm.dropna(subset=["top_city"]).groupby("segment")["top_city"]
                 .agg(lambda s: ", ".join(s.value_counts().head(3).index.astype(str))))
    md.append(city_xtab.reset_index().to_markdown(index=False))
    md.append("")

    md.append("## Figures\n")
    md.append("- [rfm_k_search.html](../figures/rfm_k_search.html)")
    md.append("- [rfm_segments_3d.html](../figures/rfm_segments_3d.html)")
    md.append("- [rfm_segment_profile.html](../figures/rfm_segment_profile.html)\n")

    path = REPORT_DIR / "phase1_rfm.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    log.info("Loading orders / items / nomenkl (cached)")
    orders = etl.load_orders()
    items = etl.load_items()
    nomenkl = etl.load_nomenkl()
    items_enriched = etl.enrich_items_with_nomenkl(items, nomenkl)

    log.info("Running RFM pipeline")
    result = rfm_mod.run(orders, items_enriched, k_search_range=range(3, 8))

    log.info("Saving artefacts")
    result.rfm.to_parquet(PROCESSED / "rfm.parquet", index=False)
    result.segment_profile.reset_index().to_parquet(PROCESSED / "rfm_segment_profile.parquet", index=False)

    log.info("Rendering plots")
    _plot_k_search(result.k_search)
    _plot_segments_3d(result.rfm)
    _plot_segment_profile(result.segment_profile)
    rep = _write_report(result)
    log.info("Wrote %s", rep)

    print("\n=== Segment profile ===")
    print(result.segment_profile.round(2).to_string())
    print("\n=== Customers per segment ===")
    print(result.rfm["segment"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
