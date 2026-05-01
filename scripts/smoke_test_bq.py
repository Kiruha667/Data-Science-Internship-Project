"""Smoke test: verify the BigQuery client can authenticate and run a trivial query.

Run from the project root:
    .venv/Scripts/python.exe scripts/smoke_test_bq.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Make src/ importable without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bigquery_client import BigQueryClient  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)


def main() -> int:
    client = BigQueryClient()
    print(f"Project: {client.project_id}")
    print(f"Service account: {client.service_account_email}")

    df, stats = client.query("SELECT 1 AS one, CURRENT_TIMESTAMP() AS now")
    print("\nSmoke query result:")
    print(df)
    print(
        f"\nJob {stats.job_id} | "
        f"{stats.bytes_processed} bytes processed | cache_hit={stats.cache_hit}"
    )

    print("\nDatasets visible to this service account:")
    for ds in client.list_datasets():
        print(f"  - {ds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
