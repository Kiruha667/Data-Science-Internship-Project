"""Run the full ETL once and show shapes/heads. Idempotent — cached.

Usage:
    .venv/Scripts/python.exe scripts/run_etl.py [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Windows default console is cp1251 — force UTF-8 so non-ASCII is safe.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import etl  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Ignore cache, rebuild from BigQuery")
    args = ap.parse_args()

    print("=== orders ===")
    orders = etl.load_orders(force_refresh=args.force)
    print(f"Shape: {orders.shape}")
    print(f"Date range: {orders['creation_date'].min()} -> {orders['creation_date'].max()}")
    print(f"Unique customers: {orders['customer_id'].nunique():,}")
    orders.info()
    print(orders.head(3).to_string())

    print("\n=== items ===")
    items = etl.load_items(force_refresh=args.force)
    print(f"Shape: {items.shape}")
    items.info()
    print(items.head(3).to_string())

    print("\n=== nomenkl ===")
    nomenkl = etl.load_nomenkl(force_refresh=args.force)
    print(f"Shape: {nomenkl.shape}")
    print(f"Brands: {nomenkl['brand'].nunique()}")
    print(f"Categories (super): {nomenkl['category_super'].nunique()}")
    print(f"Genders: {nomenkl['gender'].dropna().unique()}")
    nomenkl.info()
    print(nomenkl.head(3).to_string())

    print("\n=== derived: daily_orders ===")
    daily = etl.build_daily_orders(orders)
    print(f"Shape: {daily.shape}  |  {daily['day'].min().date()} -> {daily['day'].max().date()}")
    print(f"orders/day — mean {daily['n_orders'].mean():.1f}, max {daily['n_orders'].max()}, zero-days {(daily['n_orders']==0).sum()}")
    print(daily.head(5).to_string(index=False))
    print(daily.tail(5).to_string(index=False))

    print("\n=== derived: items enriched with nomenkl ===")
    enriched = etl.enrich_items_with_nomenkl(items, nomenkl)
    n_with_brand = enriched["brand"].notna().sum()
    print(f"Shape: {enriched.shape}")
    print(f"Coverage with brand: {n_with_brand:,}/{len(enriched):,} ({100*n_with_brand/len(enriched):.1f}%)")
    print(f"Coverage with gender: {enriched['gender'].notna().sum():,}/{len(enriched):,}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
