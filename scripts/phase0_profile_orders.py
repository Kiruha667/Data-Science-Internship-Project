"""Phase 0 — step 2: profile orders_latest.

Runs ~10 narrow queries against the deduplicated view `orders_latest`.
Each result is saved to data/raw/profile/orders_<metric>.parquet so the
markdown report can be re-rendered offline.

Metrics:
    totals           — row count, unique order_id/customer_id, date range
    null_rates       — % NULL per column
    status           — order_status distribution
    state            — order_state distribution
    delivery_mode    — breakdown of pickup vs courier vs kaspi_delivery
    payment_mode     — payment method breakdown
    total_price      — numeric describe via APPROX_QUANTILES
    orders_per_customer — histogram of orders/customer
    cancellations    — % with cancellation_reason, top reasons
    daily            — orders per day (time series)
    geography        — top cities by order count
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
log = logging.getLogger("phase0.profile_orders")

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "profile"


# ---------------------------------------------------------------------------
# Query bank. Each key -> (description, SQL). SQL is parametrised on {project}.
# Always reads from orders_latest to avoid the per-status duplicates in orders.
# ---------------------------------------------------------------------------

def queries(project: str) -> dict[str, tuple[str, str]]:
    src = f"`{project}.kaspi_raw.orders_latest`"
    return {
        "totals": (
            "row count, unique order_id, unique customer_id, date range",
            f"""
            SELECT
              COUNT(*)                       AS n_rows,
              COUNT(DISTINCT order_id)       AS unique_order_id,
              COUNT(DISTINCT order_code)     AS unique_order_code,
              COUNT(DISTINCT customer_id)    AS unique_customer_id,
              MIN(creation_date)             AS min_date,
              MAX(creation_date)             AS max_date,
              COUNTIF(customer_id IS NULL)   AS null_customer_id,
              COUNTIF(total_price IS NULL)   AS null_total_price
            FROM {src}
            """,
        ),
        "null_rates": (
            "% NULL per column (via INFORMATION_SCHEMA + COUNTIF)",
            f"""
            SELECT
              'order_id' AS column_name, COUNTIF(order_id IS NULL) AS n_nulls, COUNT(*) AS total FROM {src} UNION ALL
            SELECT 'order_code', COUNTIF(order_code IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'creation_date', COUNTIF(creation_date IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'creation_time', COUNTIF(creation_time IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'delivery_mode', COUNTIF(delivery_mode IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'is_kaspi_delivery', COUNTIF(is_kaspi_delivery IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'payment_mode', COUNTIF(payment_mode IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'state', COUNTIF(state IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'status', COUNTIF(status IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'total_price', COUNTIF(total_price IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'delivery_cost', COUNTIF(delivery_cost IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'pickup_point_id', COUNTIF(pickup_point_id IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'customer_id', COUNTIF(customer_id IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'cancellation_reason', COUNTIF(cancellation_reason IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'addr_city', COUNTIF(addr_city IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'addr_district', COUNTIF(addr_district IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'local_courier', COUNTIF(local_courier IS NULL), COUNT(*) FROM {src} UNION ALL
            SELECT 'local_rating', COUNTIF(local_rating IS NULL), COUNT(*) FROM {src}
            """,
        ),
        "status": (
            "status distribution",
            f"SELECT status, COUNT(*) AS n FROM {src} GROUP BY status ORDER BY n DESC",
        ),
        "state": (
            "state distribution",
            f"SELECT state, COUNT(*) AS n FROM {src} GROUP BY state ORDER BY n DESC",
        ),
        "delivery_mode": (
            "delivery_mode + is_kaspi_delivery crosstab",
            f"""
            SELECT delivery_mode, is_kaspi_delivery, COUNT(*) AS n
            FROM {src}
            GROUP BY delivery_mode, is_kaspi_delivery
            ORDER BY n DESC
            """,
        ),
        "payment_mode": (
            "payment_mode distribution",
            f"SELECT payment_mode, COUNT(*) AS n FROM {src} GROUP BY payment_mode ORDER BY n DESC",
        ),
        "total_price": (
            "total_price percentiles + mean/std",
            f"""
            SELECT
              COUNT(total_price)                            AS n,
              AVG(total_price)                              AS mean,
              STDDEV(total_price)                           AS stddev,
              APPROX_QUANTILES(total_price, 100)[OFFSET(1)]   AS p01,
              APPROX_QUANTILES(total_price, 100)[OFFSET(25)]  AS p25,
              APPROX_QUANTILES(total_price, 100)[OFFSET(50)]  AS p50,
              APPROX_QUANTILES(total_price, 100)[OFFSET(75)]  AS p75,
              APPROX_QUANTILES(total_price, 100)[OFFSET(90)]  AS p90,
              APPROX_QUANTILES(total_price, 100)[OFFSET(95)]  AS p95,
              APPROX_QUANTILES(total_price, 100)[OFFSET(99)]  AS p99,
              MIN(total_price)                              AS min,
              MAX(total_price)                              AS max
            FROM {src}
            """,
        ),
        "orders_per_customer": (
            "histogram: number of customers who have N orders",
            f"""
            WITH per_customer AS (
              SELECT customer_id, COUNT(DISTINCT order_id) AS n_orders
              FROM {src}
              WHERE customer_id IS NOT NULL
              GROUP BY customer_id
            )
            SELECT
              n_orders,
              COUNT(*) AS n_customers
            FROM per_customer
            GROUP BY n_orders
            ORDER BY n_orders
            """,
        ),
        "cancellations": (
            "% orders with cancellation_reason + top reasons",
            f"""
            SELECT
              cancellation_reason,
              COUNT(*) AS n
            FROM {src}
            WHERE cancellation_reason IS NOT NULL
            GROUP BY cancellation_reason
            ORDER BY n DESC
            LIMIT 50
            """,
        ),
        "daily": (
            "orders per calendar day",
            f"""
            SELECT creation_date AS day, COUNT(*) AS n
            FROM {src}
            WHERE creation_date IS NOT NULL
            GROUP BY day
            ORDER BY day
            """,
        ),
        "geography": (
            "top cities",
            f"""
            SELECT addr_city, COUNT(*) AS n
            FROM {src}
            WHERE addr_city IS NOT NULL
            GROUP BY addr_city
            ORDER BY n DESC
            LIMIT 50
            """,
        ),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = BigQueryClient()
    log.info("Connected; profiling orders_latest")

    total_bytes = 0
    results: dict[str, pd.DataFrame] = {}
    for key, (desc, sql) in queries(client.project_id).items():
        log.info("[%s] %s", key, desc)
        df, stats = client.query(sql)
        total_bytes += stats.bytes_processed
        path = OUTPUT_DIR / f"orders_{key}.parquet"
        df.to_parquet(path, index=False)
        results[key] = df
        print(f"\n--- {key} ({stats.bytes_processed/1024/1024:.1f} MiB) ---")
        # Keep console tidy: show the whole frame for small ones, head for large.
        print(df.head(30).to_string(index=False))

    log.info("Total bytes processed: %.2f MiB", total_bytes / 1024 / 1024)
    print(f"\nSaved {len(results)} parquet files to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
