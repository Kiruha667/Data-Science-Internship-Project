"""Phase 0 — step 3: profile order_items_latest.

Narrow queries against the deduplicated view. Results land in
data/raw/profile/items_<metric>.parquet.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bigquery_client import BigQueryClient  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("phase0.profile_items")

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "profile"


def queries(project: str) -> dict[str, tuple[str, str]]:
    src = f"`{project}.kaspi_raw.order_items_latest`"
    return {
        "totals": (
            "row count, unique entry_id, unique sku, date range",
            f"""
            SELECT
              COUNT(*)                          AS n_rows,
              COUNT(DISTINCT entry_id)          AS unique_entry_id,
              COUNT(DISTINCT order_code)        AS unique_order_code,
              COUNT(DISTINCT merchant_sku)      AS unique_merchant_sku,
              COUNT(DISTINCT kaspi_code)        AS unique_kaspi_code,
              COUNT(DISTINCT category)          AS unique_category,
              COUNT(DISTINCT brand)             AS unique_brand,
              MIN(order_creation_date)          AS min_date,
              MAX(order_creation_date)          AS max_date
            FROM {src}
            """,
        ),
        "null_rates": (
            "% NULL per relevant column",
            f"""
            SELECT 'order_code' AS column_name, COUNTIF(order_code IS NULL) AS n_nulls, COUNT(*) AS total FROM {src} UNION ALL
            SELECT 'entry_id',        COUNTIF(entry_id IS NULL),        COUNT(*) FROM {src} UNION ALL
            SELECT 'order_id',        COUNTIF(order_id IS NULL),        COUNT(*) FROM {src} UNION ALL
            SELECT 'merchant_sku',    COUNTIF(merchant_sku IS NULL),    COUNT(*) FROM {src} UNION ALL
            SELECT 'kaspi_code',      COUNTIF(kaspi_code IS NULL),      COUNT(*) FROM {src} UNION ALL
            SELECT 'name_kaspi',      COUNTIF(name_kaspi IS NULL),      COUNT(*) FROM {src} UNION ALL
            SELECT 'name_merchant',   COUNTIF(name_merchant IS NULL),   COUNT(*) FROM {src} UNION ALL
            SELECT 'category',        COUNTIF(category IS NULL),        COUNT(*) FROM {src} UNION ALL
            SELECT 'brand',           COUNTIF(brand IS NULL),           COUNT(*) FROM {src} UNION ALL
            SELECT 'quantity',        COUNTIF(quantity IS NULL),        COUNT(*) FROM {src} UNION ALL
            SELECT 'base_price',      COUNTIF(base_price IS NULL),      COUNT(*) FROM {src} UNION ALL
            SELECT 'total_price',     COUNTIF(total_price IS NULL),     COUNT(*) FROM {src} UNION ALL
            SELECT 'order_status',    COUNTIF(order_status IS NULL),    COUNT(*) FROM {src} UNION ALL
            SELECT 'item_status',     COUNTIF(item_status IS NULL),     COUNT(*) FROM {src} UNION ALL
            SELECT 'cancellation_reason', COUNTIF(cancellation_reason IS NULL), COUNT(*) FROM {src}
            """,
        ),
        "items_per_order": (
            "histogram: number of orders having N distinct line items",
            f"""
            WITH per_order AS (
              SELECT order_id, COUNT(DISTINCT entry_id) AS n_items
              FROM {src}
              WHERE order_id IS NOT NULL
              GROUP BY order_id
            )
            SELECT n_items, COUNT(*) AS n_orders
            FROM per_order
            GROUP BY n_items
            ORDER BY n_items
            """,
        ),
        "quantity_dist": (
            "quantity per line-item distribution",
            f"""
            SELECT quantity, COUNT(*) AS n
            FROM {src}
            WHERE quantity IS NOT NULL
            GROUP BY quantity
            ORDER BY quantity
            LIMIT 30
            """,
        ),
        "top_categories": (
            "top categories by item count + revenue",
            f"""
            SELECT
              category,
              COUNT(*)               AS n_items,
              SUM(total_price)       AS revenue,
              AVG(total_price)       AS avg_price
            FROM {src}
            WHERE category IS NOT NULL
            GROUP BY category
            ORDER BY n_items DESC
            LIMIT 50
            """,
        ),
        "top_brands": (
            "top brands by item count + revenue",
            f"""
            SELECT
              brand,
              COUNT(*)               AS n_items,
              SUM(total_price)       AS revenue,
              COUNT(DISTINCT merchant_sku) AS n_sku
            FROM {src}
            WHERE brand IS NOT NULL
            GROUP BY brand
            ORDER BY n_items DESC
            LIMIT 50
            """,
        ),
        "item_status": (
            "item_status distribution",
            f"""
            SELECT item_status, COUNT(*) AS n
            FROM {src}
            GROUP BY item_status
            ORDER BY n DESC
            """,
        ),
        "item_cancel_reasons": (
            "top cancellation reasons at line-item level",
            f"""
            SELECT cancellation_reason, COUNT(*) AS n
            FROM {src}
            WHERE cancellation_reason IS NOT NULL
            GROUP BY cancellation_reason
            ORDER BY n DESC
            LIMIT 50
            """,
        ),
        "items_price": (
            "total_price percentiles for line items",
            f"""
            SELECT
              COUNT(total_price)                              AS n,
              AVG(total_price)                                AS mean,
              STDDEV(total_price)                             AS stddev,
              APPROX_QUANTILES(total_price, 100)[OFFSET(1)]   AS p01,
              APPROX_QUANTILES(total_price, 100)[OFFSET(25)]  AS p25,
              APPROX_QUANTILES(total_price, 100)[OFFSET(50)]  AS p50,
              APPROX_QUANTILES(total_price, 100)[OFFSET(75)]  AS p75,
              APPROX_QUANTILES(total_price, 100)[OFFSET(90)]  AS p90,
              APPROX_QUANTILES(total_price, 100)[OFFSET(99)]  AS p99,
              MIN(total_price)                                AS min,
              MAX(total_price)                                AS max
            FROM {src}
            """,
        ),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = BigQueryClient()
    log.info("Connected; profiling order_items_latest")

    total_bytes = 0
    for key, (desc, sql) in queries(client.project_id).items():
        log.info("[%s] %s", key, desc)
        df, stats = client.query(sql)
        total_bytes += stats.bytes_processed
        df.to_parquet(OUTPUT_DIR / f"items_{key}.parquet", index=False)
        print(f"\n--- items_{key} ({stats.bytes_processed/1024/1024:.1f} MiB) ---")
        print(df.head(30).to_string(index=False))

    log.info("Total bytes processed: %.2f MiB", total_bytes / 1024 / 1024)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
