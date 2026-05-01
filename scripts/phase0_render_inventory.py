"""Render the inventory markdown report from cached parquet files.

Runs without touching BigQuery. Re-run this instead of phase0_inventory.py
when you only need to tweak report formatting.

Output goes to reports/private/ (git-ignored). Sanitised public versions
are derived manually.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

INVENTORY_DIR = PROJECT_ROOT / "data" / "raw" / "inventory"
REPORT_PATH = PROJECT_ROOT / "reports" / "private" / "phase0_inventory.md"

# Staging tables are daily snapshots produced by ingestion
# (e.g. orders_stage_20260304033917_x9lc). They add hundreds of rows to
# the inventory without adding information — hide them by default.
STAGING_PATTERN = re.compile(r"_stage_\d{8,14}_[a-z0-9]+$", re.IGNORECASE)


def is_staging(name: str) -> bool:
    return bool(STAGING_PATTERN.search(name))


def load_inventory() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    datasets = pd.read_parquet(INVENTORY_DIR / "datasets.parquet")
    tables = pd.read_parquet(INVENTORY_DIR / "tables.parquet")
    columns = pd.read_parquet(INVENTORY_DIR / "columns.parquet")
    storage_path = INVENTORY_DIR / "storage.parquet"
    storage = pd.read_parquet(storage_path) if storage_path.exists() else pd.DataFrame()
    return datasets, tables, columns, storage


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024:
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} PiB"


def build_report(
    datasets: pd.DataFrame,
    tables: pd.DataFrame,
    columns: pd.DataFrame,
    storage: pd.DataFrame,
) -> str:
    # Tag staging tables.
    tables = tables.copy()
    tables["is_staging"] = tables["table_name"].map(is_staging)

    # Merge in row/size stats.
    if not storage.empty:
        merged = tables.merge(
            storage[["dataset_id", "table_name", "row_count", "size_bytes", "created_at", "last_modified_at"]],
            on=["dataset_id", "table_name"],
            how="left",
        )
    else:
        merged = tables.copy()
        for c in ("row_count", "size_bytes", "created_at", "last_modified_at"):
            merged[c] = pd.NA

    core = merged[~merged["is_staging"]].copy()
    stage = merged[merged["is_staging"]].copy()

    lines: list[str] = []
    lines.append("# Phase 0 — Dataset inventory\n")
    lines.append(f"- **Datasets visible:** {len(datasets)}")
    lines.append(f"- **Tables total:** {len(merged)}")
    lines.append(f"- **Core tables (non-staging):** {len(core)}")
    lines.append(f"- **Staging snapshots (hidden):** {len(stage)}")
    if not storage.empty and not merged["size_bytes"].isna().all():
        total_bytes = merged["size_bytes"].fillna(0).sum()
        core_bytes = core["size_bytes"].fillna(0).sum()
        lines.append(f"- **Total size:** {human_bytes(total_bytes)} (core: {human_bytes(core_bytes)})")
    lines.append("")

    lines.append("## Datasets\n")
    ds_cols = [c for c in ("dataset_id", "location", "creation_time", "last_modified_time") if c in datasets.columns]
    lines.append(datasets[ds_cols].to_markdown(index=False))
    lines.append("")

    # ---- Core tables ----
    lines.append("## Core tables\n")
    core_view = core[["dataset_id", "table_name", "table_type", "row_count", "size_bytes", "created_at", "last_modified_at"]].copy()
    if "size_bytes" in core_view.columns:
        core_view["size_human"] = core_view["size_bytes"].fillna(0).map(human_bytes)
    lines.append(
        core_view.drop(columns=["size_bytes"], errors="ignore")
        .sort_values("row_count", ascending=False, na_position="last")
        .to_markdown(index=False)
    )
    lines.append("")

    # Per-table schemas for core tables only.
    for (dataset_id, tbl), _ in core.sort_values(["dataset_id", "table_name"]).groupby(["dataset_id", "table_name"], sort=False):
        tbl_cols = columns[(columns["dataset_id"] == dataset_id) & (columns["table_name"] == tbl)].copy()
        if tbl_cols.empty:
            continue
        lines.append(f"\n### `{dataset_id}.{tbl}` — {len(tbl_cols)} columns\n")
        lines.append(
            tbl_cols[["ordinal_position", "column_name", "data_type", "is_nullable"]]
            .sort_values("ordinal_position")
            .to_markdown(index=False)
        )

    # ---- Staging summary ----
    lines.append("\n## Staging snapshots (summary)\n")
    lines.append(
        "Hidden from schema listing above. These are per-run ingestion snapshots "
        "matching the pattern `*_stage_<yyyymmddhhmmss>_<suffix>`. Summary only:\n"
    )
    if stage.empty:
        lines.append("_None._")
    else:
        stage_summary = (
            stage.assign(prefix=lambda d: d["table_name"].str.extract(r"^(.*?)_stage_")[0])
            .groupby("prefix")
            .agg(
                count=("table_name", "size"),
                rows_total=("row_count", "sum"),
                size_total=("size_bytes", "sum"),
                earliest=("created_at", "min"),
                latest=("created_at", "max"),
            )
            .reset_index()
            .sort_values("count", ascending=False)
        )
        stage_summary["rows_total"] = stage_summary["rows_total"].fillna(0).astype("int64")
        stage_summary["size_total_human"] = stage_summary["size_total"].fillna(0).map(human_bytes)
        lines.append(
            stage_summary.drop(columns=["size_total"])
            .to_markdown(index=False)
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    datasets, tables, columns, storage = load_inventory()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(datasets, tables, columns, storage)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_PATH} ({len(report):,} chars)")

    core = tables[~tables["table_name"].map(is_staging)]
    print("\nCore tables quick view:")
    print(core.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
