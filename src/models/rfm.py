"""RFM (Recency / Frequency / Monetary) segmentation with K-means.

Pipeline:
    orders + items + nomenkl  →  per-customer RFM + enrichment  →
    log + scale  →  pick k (silhouette over elbow)  →  KMeans  →
    name segments by their R/F/M profile.

The enrichment adds, per customer:
    - top_category (mode of the categories they buy)
    - top_brand (mode from nomenkl join, if known)
    - top_city (mode of addr_city across their orders)
    - n_completed, n_cancelled (lifecycle outcome counts)
    - avg_basket_items
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RFM table
# ---------------------------------------------------------------------------

def compute_rfm(
    orders: pd.DataFrame,
    snapshot_date: pd.Timestamp | None = None,
    completed_only: bool = True,
) -> pd.DataFrame:
    """Per-customer Recency / Frequency / Monetary.

    snapshot_date defaults to (max creation_date + 1 day).
    completed_only=True restricts the spend calculation to non-cancelled
    orders so that big returned/cancelled tickets do not inflate Monetary.
    """
    o = orders.copy()
    o["creation_date"] = pd.to_datetime(o["creation_date"])
    if snapshot_date is None:
        snapshot_date = o["creation_date"].max() + pd.Timedelta(days=1)

    if completed_only:
        spend_src = o[o["status"] == "COMPLETED"]
    else:
        spend_src = o

    rfm = (
        o.groupby("customer_id")
        .agg(
            recency_days=("creation_date", lambda s: (snapshot_date - s.max()).days),
            frequency=("order_id", "nunique"),
            first_order=("creation_date", "min"),
            last_order=("creation_date", "max"),
            n_cancelled=("status", lambda s: (s == "CANCELLED").sum()),
            n_completed=("status", lambda s: (s == "COMPLETED").sum()),
        )
        .reset_index()
    )

    monetary = (
        spend_src.groupby("customer_id")["total_price"]
        .sum().rename("monetary").reset_index()
    )
    rfm = rfm.merge(monetary, on="customer_id", how="left")
    rfm["monetary"] = rfm["monetary"].fillna(0.0)
    rfm["customer_lifetime_days"] = (
        (pd.to_datetime(rfm["last_order"]) - pd.to_datetime(rfm["first_order"])).dt.days
    )
    return rfm


def enrich_rfm(
    rfm: pd.DataFrame,
    orders: pd.DataFrame,
    items_enriched: pd.DataFrame,
) -> pd.DataFrame:
    """Adds top_category / top_brand / top_city / avg_basket_items."""
    o = orders[["order_id", "customer_id", "addr_city"]]
    items = items_enriched.merge(o[["order_id", "customer_id"]], on="order_id", how="left")

    def _safe_mode(s: pd.Series):
        s = s.dropna()
        return s.mode().iloc[0] if not s.empty else None

    cust_cat = (items.groupby("customer_id")["category"].agg(_safe_mode).rename("top_category"))
    cust_brand = (items.groupby("customer_id")["brand"].agg(_safe_mode).rename("top_brand"))

    city = (
        orders.dropna(subset=["addr_city"])
        .groupby("customer_id")["addr_city"]
        .agg(_safe_mode).rename("top_city")
    )
    basket = (items.groupby(["order_id", "customer_id"])["entry_id"].nunique()
              .reset_index().groupby("customer_id")["entry_id"].mean()
              .rename("avg_basket_items"))

    return (
        rfm.merge(cust_cat, on="customer_id", how="left")
        .merge(cust_brand, on="customer_id", how="left")
        .merge(city, on="customer_id", how="left")
        .merge(basket, on="customer_id", how="left")
    )


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

@dataclass
class RFMClusterResult:
    rfm: pd.DataFrame                 # input RFM (enriched) + cluster column
    scaler: StandardScaler
    feature_cols: list[str]           # columns fed to K-means
    kmeans: KMeans
    k_search: pd.DataFrame            # k vs inertia/silhouette
    segment_profile: pd.DataFrame     # per-cluster summary
    segment_names: dict[int, str]     # cluster id -> human name


def _log_features(rfm: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=rfm.index)
    # Recency: smaller is better; log1p to compress the long right tail.
    out["log_recency"] = np.log1p(rfm["recency_days"].clip(lower=0))
    out["log_frequency"] = np.log1p(rfm["frequency"])
    out["log_monetary"] = np.log1p(rfm["monetary"].clip(lower=0))
    return out


def search_k(
    rfm: pd.DataFrame,
    feature_cols: list[str],
    k_values: range = range(2, 9),
    sample_size: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    X = rfm[feature_cols].to_numpy()
    rng = np.random.default_rng(random_state)
    if len(X) > sample_size:
        idx = rng.choice(len(X), sample_size, replace=False)
        X_sil = X[idx]
    else:
        X_sil = X

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(X)
        labels_sil = km.predict(X_sil)
        sil = silhouette_score(X_sil, labels_sil) if k > 1 else float("nan")
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        log.info("k=%d  inertia=%.1f  silhouette=%.3f", k, km.inertia_, sil)
    return pd.DataFrame(rows)


def fit_kmeans(
    rfm: pd.DataFrame,
    k: int,
    feature_cols: list[str] | None = None,
    random_state: int = 42,
) -> tuple[KMeans, StandardScaler, pd.DataFrame, list[str]]:
    rfm = rfm.copy()
    log_feats = _log_features(rfm)
    rfm[log_feats.columns.tolist()] = log_feats
    cols = feature_cols or log_feats.columns.tolist()
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[cols])
    km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    rfm["cluster"] = km.fit_predict(X)
    return km, scaler, rfm, cols


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Rule-based naming using cancellation rate, recency, frequency and monetary.

    Order matters — first matching rule wins:
        cancellation_rate > 50% → "Cancellation-prone"
        frequency >= 2 AND monetary above median  → "Champions"
        recency < 90 days AND frequency < 2       → "New / Active"
        recency > 300 days AND frequency < 1.5    → "Lost / One-Timer"
        otherwise                                  → "At Risk"

    Falls back to a generic "Segment <id>" if multiple clusters end up
    with the same name (defensive — duplicates would be a clustering bug).
    """
    monetary_median = profile["monetary_mean"].median()
    names: dict[int, str] = {}
    for cluster_id, row in profile.iterrows():
        if row["cancellation_rate"] > 0.5:
            label = "Cancellation-prone"
        elif row["frequency_mean"] >= 2.0 and row["monetary_mean"] >= monetary_median:
            label = "Champions"
        elif row["recency_days_mean"] < 90 and row["frequency_mean"] < 2.0:
            label = "New / Active"
        elif row["recency_days_mean"] > 300 and row["frequency_mean"] < 1.5:
            label = "Lost / One-Timer"
        else:
            label = "At Risk"
        names[cluster_id] = label

    # Disambiguate any duplicates with a (#) suffix.
    used: dict[str, int] = {}
    for cid, lbl in list(names.items()):
        used[lbl] = used.get(lbl, 0) + 1
        if used[lbl] > 1:
            names[cid] = f"{lbl} #{used[lbl]}"
    return names


def build_segment_profile(rfm: pd.DataFrame, cluster_col: str = "cluster") -> pd.DataFrame:
    grp = rfm.groupby(cluster_col)
    prof = pd.DataFrame({
        "n_customers": grp.size(),
        "recency_days_mean": grp["recency_days"].mean(),
        "frequency_mean": grp["frequency"].mean(),
        "monetary_mean": grp["monetary"].mean(),
        "monetary_total": grp["monetary"].sum(),
        "cancellation_rate": grp["n_cancelled"].sum() / grp["frequency"].sum(),
    })
    prof["share_customers"] = prof["n_customers"] / prof["n_customers"].sum()
    prof["share_revenue"] = prof["monetary_total"] / prof["monetary_total"].sum()
    return prof


def run(
    orders: pd.DataFrame,
    items_enriched: pd.DataFrame,
    k_choice: int | None = None,
    k_search_range: range = range(2, 8),
) -> RFMClusterResult:
    """End-to-end. Picks k by max silhouette in the search range if k_choice is None."""
    log.info("Computing RFM for %d orders", len(orders))
    rfm = compute_rfm(orders)
    log.info("Enriching RFM with category/brand/city")
    rfm = enrich_rfm(rfm, orders, items_enriched)

    log.info("k search over %s", list(k_search_range))
    log_feats = _log_features(rfm)
    feature_cols = log_feats.columns.tolist()
    rfm_with_feats = rfm.copy()
    rfm_with_feats[feature_cols] = log_feats
    scaler_search = StandardScaler()
    rfm_scaled = rfm_with_feats.copy()
    rfm_scaled[feature_cols] = scaler_search.fit_transform(rfm_scaled[feature_cols])
    k_search_df = search_k(rfm_scaled, feature_cols, k_search_range)

    if k_choice is None:
        k_choice = int(k_search_df.loc[k_search_df["silhouette"].idxmax(), "k"])
        log.info("Selected k=%d (max silhouette)", k_choice)

    km, scaler, rfm_with_clusters, used_cols = fit_kmeans(rfm, k_choice, feature_cols)
    profile = build_segment_profile(rfm_with_clusters)
    names = name_segments(profile)
    rfm_with_clusters["segment"] = rfm_with_clusters["cluster"].map(names)
    profile["segment"] = profile.index.map(names)

    return RFMClusterResult(
        rfm=rfm_with_clusters,
        scaler=scaler,
        feature_cols=used_cols,
        kmeans=km,
        k_search=k_search_df,
        segment_profile=profile,
        segment_names=names,
    )
