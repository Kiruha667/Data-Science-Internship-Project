"""Phase 0 — step 1: inventory datasets and tables visible to the SA.

Outputs:
    data/raw/inventory/datasets.parquet
    data/raw/inventory/tables.parquet
    data/raw/inventory/columns.parquet
    data/raw/inventory/storage.parquet
    reports/phase0_inventory.md   — human-readable summary

Run from the project root:
    .venv/Scripts/python.exe scripts/phase0_inventory.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml
from google.api_core.exceptions import BadRequest, Forbidden, NotFound

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bigquery_client import BigQueryClient  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("phase0.inventory")


OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "inventory"
# Full, unsanitised report goes under reports/private/ (git-ignored). A
# sanitised version for the repo is produced separately once we know what's
# safe to publish.
REPORT_PATH = PROJECT_ROOT / "reports" / "private" / "phase0_inventory.md"
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_sql_templates() -> dict[str, str]:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["phase0"]["sql"]


def list_datasets(client: BigQueryClient, sql: str) -> pd.DataFrame:
    try:
        df, _ = client.query(sql, params={"project": client.project_id})
    except Forbidden as e:
        log.warning("INFORMATION_SCHEMA.SCHEMATA forbidden; falling back to list_datasets API. %s", e)
        df = pd.DataFrame()
    # Restricted service accounts can see their own datasets via the
    # Datasets API but not via project-level INFORMATION_SCHEMA. Fall back
    # on empty results too, not just on Forbidden.
    if df.empty:
        log.info("SCHEMATA returned no rows; falling back to list_datasets API.")
        ids = client.list_datasets()
        df = pd.DataFrame({"dataset_id": ids})
    return df


def list_tables(client: BigQueryClient, dataset_id: str, sql: str) -> pd.DataFrame:
    try:
        df, _ = client.query(sql, params={"project": client.project_id, "dataset": dataset_id})
    except (Forbidden, NotFound) as e:
        log.warning("Could not read tables for %s via INFORMATION_SCHEMA: %s", dataset_id, e)
        ids = client.list_tables(dataset_id)
        df = pd.DataFrame({"dataset_id": dataset_id, "table_name": ids, "table_type": None})
    return df


def list_dataset_columns(client: BigQueryClient, dataset_id: str, sql: str) -> pd.DataFrame:
    """Fetch columns for every table in the dataset in a single query.

    INFORMATION_SCHEMA.COLUMNS has a fixed ~10 MiB minimum scan; filtering
    by table_name would waste that on every table (859× in this project).
    """
    df, _ = client.query(sql, params={"project": client.project_id, "dataset": dataset_id})
    df.insert(0, "dataset_id", dataset_id)
    return df


def list_storage(client: BigQueryClient, dataset_id: str, sql: str) -> pd.DataFrame:
    """Storage stats come from legacy __TABLES__. May be denied by IAM or
    blocked by BQ semantics; swallow & skip so the rest of the inventory
    still writes out."""
    try:
        df, _ = client.query(sql, params={"project": client.project_id, "dataset": dataset_id})
    except (Forbidden, NotFound, BadRequest) as e:
        log.warning("Storage stats unavailable for %s: %s", dataset_id, e)
        df = pd.DataFrame(columns=["table_name", "row_count", "size_bytes", "created_at", "last_modified_at"])
    df.insert(0, "dataset_id", dataset_id)
    return df


def build_markdown_report(
    datasets: pd.DataFrame,
    tables: pd.DataFrame,
    columns: pd.DataFrame,
    storage: pd.DataFrame,
    project_id: str,
    sa_email: str,
) -> str:
    lines: list[str] = []
    lines.append(f"# Phase 0 — Dataset inventory\n")
    lines.append(f"- **Project:** `{project_id}`")
    lines.append(f"- **Service account:** `{sa_email}`")
    lines.append(f"- **Datasets visible:** {len(datasets)}")
    lines.append(f"- **Tables visible:** {len(tables)}\n")

    lines.append("## Datasets\n")
    lines.append(datasets.to_markdown(index=False))
    lines.append("")

    if not storage.empty:
        merged = storage.merge(
            tables[["dataset_id", "table_name", "table_type"]],
            on=["dataset_id", "table_name"],
            how="left",
        )
    else:
        merged = tables.copy()
        merged["row_count"] = None
        merged["size_bytes"] = None

    for dataset_id, grp in merged.groupby("dataset_id"):
        lines.append(f"\n## Dataset `{dataset_id}` — {len(grp)} tables\n")
        cols = [c for c in ("table_name", "table_type", "row_count", "size_bytes") if c in grp.columns]
        lines.append(grp[cols].sort_values("table_name").to_markdown(index=False))

        for _, row in grp.sort_values("table_name").iterrows():
            tbl = row["table_name"]
            col_slice = columns[(columns["dataset_id"] == dataset_id) & (columns["table_name"] == tbl)]
            if col_slice.empty:
                continue
            lines.append(f"\n### `{dataset_id}.{tbl}` — schema ({len(col_slice)} columns)\n")
            lines.append(
                col_slice[["ordinal_position", "column_name", "data_type", "is_nullable"]]
                .sort_values("ordinal_position")
                .to_markdown(index=False)
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sql = load_sql_templates()

    client = BigQueryClient()
    log.info("Connected as %s", client.service_account_email)

    datasets = list_datasets(client, sql["list_datasets"])
    print("\nDatasets visible to this service account:")
    print(datasets.to_string(index=False))
    datasets.to_parquet(OUTPUT_DIR / "datasets.parquet", index=False)

    if datasets.empty:
        log.error("No datasets visible — check IAM permissions.")
        return 1

    tables_frames: list[pd.DataFrame] = []
    columns_frames: list[pd.DataFrame] = []
    storage_frames: list[pd.DataFrame] = []

    for ds in datasets["dataset_id"]:
        log.info("Listing tables in %s", ds)
        tbl_df = list_tables(client, ds, sql["list_tables"])
        if "dataset_id" not in tbl_df.columns:
            tbl_df.insert(0, "dataset_id", ds)
        tables_frames.append(tbl_df)

        log.info("Reading storage stats for %s", ds)
        storage_frames.append(list_storage(client, ds, sql["table_storage"]))

        log.info("Reading columns for all tables in %s (single query)", ds)
        try:
            columns_frames.append(list_dataset_columns(client, ds, sql["dataset_columns"]))
        except Exception as e:  # noqa: BLE001 — log & continue
            log.warning("Failed to read columns for %s: %s", ds, e)

    tables = pd.concat(tables_frames, ignore_index=True) if tables_frames else pd.DataFrame()
    columns = pd.concat(columns_frames, ignore_index=True) if columns_frames else pd.DataFrame()
    storage = pd.concat(storage_frames, ignore_index=True) if storage_frames else pd.DataFrame()

    tables.to_parquet(OUTPUT_DIR / "tables.parquet", index=False)
    columns.to_parquet(OUTPUT_DIR / "columns.parquet", index=False)
    if not storage.empty:
        storage.to_parquet(OUTPUT_DIR / "storage.parquet", index=False)

    print("\n=== Tables ===")
    print(tables.to_string(index=False))
    print(f"\n=== Columns: {len(columns)} rows across {columns['table_name'].nunique() if not columns.empty else 0} tables ===")

    report = build_markdown_report(
        datasets=datasets,
        tables=tables,
        columns=columns,
        storage=storage,
        project_id=client.project_id,
        sa_email=client.service_account_email,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    log.info("Wrote %s", REPORT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
