"""ETL layer: read the Kaspi views once, cache as parquet, serve every module.

Every loader follows the same contract:

    load_X(force_refresh=False, max_age_hours=24) -> pd.DataFrame

If a fresh cache file exists under ``data/processed/``, it is returned
without hitting BigQuery. Pass ``force_refresh=True`` to rebuild.

Column selection is explicit for cost reasons — scanning all columns of
order_items (incl. raw_json) would bill ~80 MiB per refresh.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import db_dtypes  # noqa: F401 — registers dbdate/dbtime for parquet round-trip
import pandas as pd

from src.bigquery_client import BigQueryClient

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ---------------------------------------------------------------------------
# Column catalogues — single source of truth for what each module may read.
# ---------------------------------------------------------------------------

ORDERS_COLUMNS = [
    # identity + time
    "order_id", "order_code", "creation_date", "creation_time",
    # customer (PII — stays local in data/processed)
    "customer_id",
    # commerce
    "delivery_mode", "is_kaspi_delivery", "payment_mode", "pre_order",
    "state", "status",
    "total_price", "delivery_cost", "delivery_cost_for_seller",
    "credit_term", "signature_required", "express",
    # outcome
    "cancellation_reason",
    # geo (partial: addr_city ~50% filled, lat/lng a subset)
    "addr_city", "addr_lat", "addr_lng",
    # lifecycle timestamps (for funnel/cancellation timing features)
    "approved_by_bank_at", "planned_delivery_at",
    "courier_transmission_planning_at", "courier_transmission_at",
    "local_status_updated_at",
    # optional
    "pickup_point_id", "returned_to_warehouse",
]

ITEMS_COLUMNS = [
    "order_id", "order_code", "order_creation_date",
    "entry_id", "entry_number",
    "merchant_sku", "kaspi_code",
    "name_kaspi", "name_merchant",
    "category",
    "quantity", "base_price", "total_price",
    "order_status",
]

NOMENKL_COLUMNS = [
    "code_1c", "nomenklatura", "brand",
    "category_super", "category", "size_group",
    "gender", "seazon", "size_final",
]


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_path(name: str) -> Path:
    return PROCESSED_DIR / f"{name}.parquet"


def _is_fresh(path: Path, max_age_hours: float) -> bool:
    if not path.exists():
        return False
    age_h = (time.time() - path.stat().st_mtime) / 3600.0
    return age_h < max_age_hours


# BQ NUMERIC columns come back as pandas `object` holding decimal.Decimal.
# Aggregations work but are 10-100x slower. Cast on load.
_NUMERIC_CAST: dict[str, list[str]] = {
    "orders": ["total_price", "delivery_cost", "delivery_cost_for_seller"],
    "items": ["base_price", "total_price"],
    "nomenkl": [],
}


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns and df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


def _load_or_query(
    name: str,
    sql: str,
    client: BigQueryClient | None,
    force_refresh: bool,
    max_age_hours: float,
) -> pd.DataFrame:
    path = _cache_path(name)
    if not force_refresh and _is_fresh(path, max_age_hours):
        age_h = (time.time() - path.stat().st_mtime) / 3600.0
        log.info("Cache hit for %s (%.1f h old): %s", name, age_h, path)
        return pd.read_parquet(path)

    client = client or BigQueryClient()
    log.info("Cache miss for %s — querying BigQuery", name)
    df, stats = client.query(sql)
    df = _coerce_numeric(df, _NUMERIC_CAST.get(name, []))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info(
        "Saved %s: %d rows, %.1f MiB billed, cached at %s",
        name, len(df), stats.bytes_billed / 1024 / 1024, path,
    )
    return df


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_orders(
    client: BigQueryClient | None = None,
    force_refresh: bool = False,
    max_age_hours: float = 24,
) -> pd.DataFrame:
    """Deduplicated orders fact table (one row per order_id)."""
    col_list = ", ".join(ORDERS_COLUMNS)
    c = client or BigQueryClient()
    sql = f"SELECT {col_list} FROM `{c.project_id}.kaspi_raw.orders_latest`"
    return _load_or_query("orders", sql, c, force_refresh, max_age_hours)


def load_items(
    client: BigQueryClient | None = None,
    force_refresh: bool = False,
    max_age_hours: float = 24,
) -> pd.DataFrame:
    """Deduplicated order line items (one row per entry_id)."""
    col_list = ", ".join(ITEMS_COLUMNS)
    c = client or BigQueryClient()
    sql = f"SELECT {col_list} FROM `{c.project_id}.kaspi_raw.order_items_latest`"
    return _load_or_query("items", sql, c, force_refresh, max_age_hours)


def load_nomenkl(
    client: BigQueryClient | None = None,
    force_refresh: bool = False,
    max_age_hours: float = 168,  # 1 week — nomenkl rarely changes
) -> pd.DataFrame:
    """Product catalogue (brand/gender/season/size)."""
    col_list = ", ".join(NOMENKL_COLUMNS)
    c = client or BigQueryClient()
    sql = f"SELECT {col_list} FROM `{c.project_id}.kaspi_raw.nomenkl`"
    return _load_or_query("nomenkl", sql, c, force_refresh, max_age_hours)


# ---------------------------------------------------------------------------
# Derived views
# ---------------------------------------------------------------------------

def build_daily_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Daily order count series for the forecast module.

    Uses the full calendar range between min and max creation_date and
    fills missing days with 0 (a required step before training Prophet /
    LightGBM time-series features).
    """
    daily = (
        orders.assign(day=pd.to_datetime(orders["creation_date"]))
        .groupby("day", as_index=False)
        .agg(n_orders=("order_id", "nunique"),
             revenue=("total_price", "sum"),
             cancelled=("status", lambda s: (s == "CANCELLED").sum()))
    )
    full_range = pd.date_range(daily["day"].min(), daily["day"].max(), freq="D")
    daily = (
        daily.set_index("day")
        .reindex(full_range, fill_value=0)
        .rename_axis("day")
        .reset_index()
    )
    daily["revenue"] = daily["revenue"].astype(float)
    return daily


def enrich_items_with_nomenkl(
    items: pd.DataFrame, nomenkl: pd.DataFrame
) -> pd.DataFrame:
    """Join items ↔ nomenkl on merchant_sku == code_1c.

    nomenkl has multiple rows per code_1c (one per size). Deduplicate on
    code_1c first — brand / gender / season / category_super are constant
    per product family so taking the first row is safe. Without this the
    merge would blow up the row count.
    """
    nomenkl_unique = nomenkl.drop_duplicates(subset="code_1c", keep="first")
    cat_fallback = items["category"]
    joined = items.merge(
        nomenkl_unique.rename(columns={"category": "category_nomenkl"}),
        how="left",
        left_on="merchant_sku",
        right_on="code_1c",
    )
    # Prefer Kaspi category; fall back to nomenkl category_super when missing.
    joined["category"] = cat_fallback.fillna(joined["category_super"])
    return joined
