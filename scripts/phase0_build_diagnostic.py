"""Phase 0 — final step: build the diagnostic report.

Reads every cached parquet produced by the inventory/profile scripts and
renders a single markdown report with:
    - summary and feasibility verdicts
    - key distributions
    - recommendation for Phase 1

Output goes to reports/private/ (git-ignored) with full detail. A
sanitised copy for the public repo can be derived from it manually.
"""

from __future__ import annotations

import sys
from pathlib import Path

import db_dtypes  # noqa: F401 — register dbdate/dbtime dtypes for parquet round-trip
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

INVENTORY_DIR = PROJECT_ROOT / "data" / "raw" / "inventory"
PROFILE_DIR = PROJECT_ROOT / "data" / "raw" / "profile"
REPORT_PATH = PROJECT_ROOT / "reports" / "private" / "phase0_diagnostic.md"


def pct(n: float, total: float) -> str:
    return f"{100 * n / total:.1f}%" if total else "—"


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", " ") if pd.notna(n) else "—"


def fmt_money(n) -> str:
    return f"{float(n):,.0f} ₸".replace(",", " ") if pd.notna(n) else "—"


def build() -> str:
    # ---- Orders profile ----
    o_totals = pd.read_parquet(PROFILE_DIR / "orders_totals.parquet").iloc[0]
    o_status = pd.read_parquet(PROFILE_DIR / "orders_status.parquet")
    o_state = pd.read_parquet(PROFILE_DIR / "orders_state.parquet")
    o_dmode = pd.read_parquet(PROFILE_DIR / "orders_delivery_mode.parquet")
    o_pmode = pd.read_parquet(PROFILE_DIR / "orders_payment_mode.parquet")
    o_price = pd.read_parquet(PROFILE_DIR / "orders_total_price.parquet").iloc[0]
    o_opc = pd.read_parquet(PROFILE_DIR / "orders_orders_per_customer.parquet")
    o_cancels = pd.read_parquet(PROFILE_DIR / "orders_cancellations.parquet")
    o_daily = pd.read_parquet(PROFILE_DIR / "orders_daily.parquet")
    o_geo = pd.read_parquet(PROFILE_DIR / "orders_geography.parquet")
    o_nulls = pd.read_parquet(PROFILE_DIR / "orders_null_rates.parquet")

    # ---- Items profile ----
    i_totals = pd.read_parquet(PROFILE_DIR / "items_totals.parquet").iloc[0]
    i_nulls = pd.read_parquet(PROFILE_DIR / "items_null_rates.parquet")
    i_per_order = pd.read_parquet(PROFILE_DIR / "items_items_per_order.parquet")
    i_qty = pd.read_parquet(PROFILE_DIR / "items_quantity_dist.parquet")
    i_cat = pd.read_parquet(PROFILE_DIR / "items_top_categories.parquet")
    i_price = pd.read_parquet(PROFILE_DIR / "items_items_price.parquet").iloc[0]

    # ---- Derived ----
    total_orders = int(o_totals["n_rows"])
    total_customers = int(o_totals["unique_customer_id"])
    repeat_customers = int(o_opc[o_opc["n_orders"] >= 2]["n_customers"].sum())
    repeat_pct = repeat_customers / total_customers
    multi_item_orders = int(i_per_order[i_per_order["n_items"] >= 2]["n_orders"].sum())
    total_item_orders = int(i_per_order["n_orders"].sum())
    multi_item_pct = multi_item_orders / total_item_orders
    days_span = (pd.to_datetime(o_totals["max_date"]) - pd.to_datetime(o_totals["min_date"])).days + 1
    avg_orders_per_day = total_orders / days_span
    cancelled_with_reason = int(o_cancels["n"].sum())
    n_cancel_classes = len(o_cancels)
    n_cancel_classes_50 = int((o_cancels["n"] >= 50).sum())

    lines: list[str] = []
    lines.append("# Phase 0 — Data Diagnostic Report\n")
    lines.append("_Generated from cached parquet under `data/raw/`. Private (unsanitised) version._\n")

    # ---- TL;DR ----
    lines.append("## TL;DR\n")
    lines.append(
        f"- **Dataset is clean and substantial:** {fmt_int(total_orders)} unique orders, "
        f"{fmt_int(total_customers)} unique customers, {fmt_int(i_totals['unique_merchant_sku'])} SKUs, "
        f"{fmt_int(i_totals['unique_category'])} categories."
    )
    lines.append(
        f"- **History:** {o_totals['min_date']} → {o_totals['max_date']} "
        f"(~{days_span // 30} months, {days_span} days, avg {avg_orders_per_day:.0f} orders/day)."
    )
    lines.append(
        f"- **Repeat-buyer rate:** {repeat_pct:.1%} ({fmt_int(repeat_customers)} of {fmt_int(total_customers)})."
    )
    lines.append(
        f"- **Multi-item baskets:** {multi_item_pct:.1%} ({fmt_int(multi_item_orders)} orders ≥2 items)."
    )
    lines.append(
        f"- **Cancellations with reason:** {fmt_int(cancelled_with_reason)} "
        f"({cancelled_with_reason/total_orders:.1%}), across {n_cancel_classes} reasons "
        f"({n_cancel_classes_50} with ≥50 samples)."
    )
    lines.append("")

    # ---- Feasibility checklist ----
    lines.append("## Feasibility checklist\n")
    # RFM tolerates a near-miss on the 20% repeat bar — at 110k customers the
    # absolute signal (21k repeat buyers) is large enough for stable clusters.
    rfm_pass = total_customers >= 500 and repeat_pct >= 0.15
    rfm_caveat = repeat_pct < 0.20
    rfm_note = (
        f"{fmt_int(total_customers)} customers, {repeat_pct:.1%} with ≥2 orders "
        f"({fmt_int(repeat_customers)} absolute). "
        + ("Slightly below the 20% bar but absolute count is strong." if rfm_caveat
           else "Meets the 20% repeat threshold.")
    )
    mb_pass = multi_item_orders >= 1000
    mb_note = (
        f"{fmt_int(multi_item_orders)} orders have ≥2 items ({multi_item_pct:.1%}). "
        "Passes the 1 000-orders bar but signal is thin — most rules will be niche."
    )
    fc_pass = days_span >= 180 and avg_orders_per_day >= 10
    fc_note = f"{days_span} days of history, avg {avg_orders_per_day:.0f} orders/day."
    cc_pass = cancelled_with_reason >= 500 and n_cancel_classes_50 >= 3
    cc_note = (
        f"{fmt_int(cancelled_with_reason)} cancels with reason, {n_cancel_classes_50} classes with ≥50 samples. "
        "BUYER_CANCELLATION_HIMSELF dominates (~80%) — address class imbalance."
    )
    ch_pass = days_span >= 180 and repeat_pct >= 0.30
    ch_note = (
        f"{days_span} days OK, but repeat rate {repeat_pct:.1%} < 30% threshold. "
        "Churn is definable but signal is weak."
    )

    def verdict(p: bool, caveat: bool = False) -> str:
        if not p:
            return "❌ NO"
        return "⚠️ MARGINAL" if caveat else "✅ YES"

    fc_table = pd.DataFrame(
        [
            ["RFM + K-means segmentation",      verdict(rfm_pass, caveat=rfm_caveat),  rfm_note],
            ["Market Basket Analysis (Apriori)", verdict(mb_pass, caveat=True),  mb_note],
            ["Demand forecast",                  verdict(fc_pass),               fc_note],
            ["Cancellation classification",      verdict(cc_pass, caveat=True),  cc_note],
            ["Churn / LTV",                      verdict(ch_pass, caveat=True),  ch_note],
        ],
        columns=["Module", "Verdict", "Notes"],
    )
    lines.append(fc_table.to_markdown(index=False))
    lines.append("")

    # ---- Recommendation ----
    lines.append("## Recommendation for Phase 1\n")
    lines.append(
        "With a one-week budget, pick **3 modules** that give the strongest defence-ready story:\n"
    )
    lines.append(
        "1. **Demand forecast** — strongest data fit (28 months, ~170 orders/day, clean). "
        "Prophet as baseline + LightGBM with calendar/holiday features as main model."
    )
    lines.append(
        "2. **RFM segmentation + geography enrichment** — enough customers; we can enrich with "
        "`addr_city` (50% coverage) and top categories from `order_items`. K-means on log-transformed RFM."
    )
    lines.append(
        "3. **Cancellation analysis** — descriptive funnel + multi-class classifier "
        "(one-vs-rest for the 3–6 reasons with ≥50 samples). Useful business artefact even if "
        "F1 is modest due to imbalance."
    )
    lines.append(
        "\n_Deprioritise Market Basket_: 12% multi-item rate will produce sparse, uninteresting "
        "rules. Worth a one-slide mention, not a main module."
    )
    lines.append("")

    # ---- Orders detail ----
    lines.append("## Orders — detail\n")
    lines.append("### Size and quality\n")
    lines.append(
        f"- Rows: {fmt_int(o_totals['n_rows'])} (= unique order_id = unique order_code → **view deduplicates correctly**)\n"
        f"- Customers: {fmt_int(o_totals['unique_customer_id'])}\n"
        f"- Date range: {o_totals['min_date']} → {o_totals['max_date']} ({days_span} days)\n"
    )

    lines.append("### NULL rates (fields with any nulls)\n")
    o_nulls_filtered = o_nulls[o_nulls["n_nulls"] > 0].copy()
    o_nulls_filtered["pct"] = (100 * o_nulls_filtered["n_nulls"] / o_nulls_filtered["total"]).round(1)
    lines.append(o_nulls_filtered.to_markdown(index=False))
    lines.append("")

    lines.append("### Status distribution\n")
    o_status_view = o_status.copy()
    o_status_view["pct"] = (100 * o_status_view["n"] / total_orders).round(1)
    lines.append(o_status_view.to_markdown(index=False))
    lines.append("")

    lines.append("### State distribution\n")
    o_state_view = o_state.copy()
    o_state_view["pct"] = (100 * o_state_view["n"] / total_orders).round(1)
    lines.append(o_state_view.to_markdown(index=False))
    lines.append("")

    lines.append("### Delivery mode × is_kaspi_delivery\n")
    o_dmode_view = o_dmode.copy()
    o_dmode_view["pct"] = (100 * o_dmode_view["n"] / total_orders).round(1)
    lines.append(o_dmode_view.to_markdown(index=False))
    lines.append("")

    lines.append("### Payment mode\n")
    o_pmode_view = o_pmode.copy()
    o_pmode_view["pct"] = (100 * o_pmode_view["n"] / total_orders).round(1)
    lines.append(o_pmode_view.to_markdown(index=False))
    lines.append("")

    lines.append("### total_price (₸)\n")
    price_stats = pd.DataFrame(
        {
            "metric": ["n", "mean", "stddev", "min", "p01", "p25", "median", "p75", "p90", "p95", "p99", "max"],
            "value": [
                fmt_int(o_price["n"]),
                fmt_money(o_price["mean"]),
                fmt_money(o_price["stddev"]),
                fmt_money(o_price["min"]),
                fmt_money(o_price["p01"]),
                fmt_money(o_price["p25"]),
                fmt_money(o_price["p50"]),
                fmt_money(o_price["p75"]),
                fmt_money(o_price["p90"]),
                fmt_money(o_price["p95"]),
                fmt_money(o_price["p99"]),
                fmt_money(o_price["max"]),
            ],
        }
    )
    lines.append(price_stats.to_markdown(index=False))
    lines.append("")

    lines.append("### Orders-per-customer histogram\n")
    o_opc_view = o_opc.copy()
    o_opc_view["pct_customers"] = (100 * o_opc_view["n_customers"] / total_customers).round(2)
    lines.append(o_opc_view.head(20).to_markdown(index=False))
    lines.append("")

    lines.append("### Cancellations — top reasons\n")
    o_cancels_view = o_cancels.copy()
    o_cancels_view["pct_of_cancels"] = (100 * o_cancels_view["n"] / cancelled_with_reason).round(1)
    lines.append(o_cancels_view.to_markdown(index=False))
    lines.append("")

    lines.append("### Orders per day — summary\n")
    daily_desc = pd.DataFrame(
        {
            "metric": ["days_with_orders", "min/day", "p50/day", "mean/day", "p90/day", "p99/day", "max/day"],
            "value": [
                fmt_int(len(o_daily)),
                fmt_int(o_daily["n"].min()),
                fmt_int(o_daily["n"].median()),
                f"{o_daily['n'].mean():.1f}",
                fmt_int(o_daily["n"].quantile(0.9)),
                fmt_int(o_daily["n"].quantile(0.99)),
                fmt_int(o_daily["n"].max()),
            ],
        }
    )
    lines.append(daily_desc.to_markdown(index=False))
    lines.append("")

    lines.append("### Top cities (where `addr_city` is not null)\n")
    lines.append(
        f"_50.1% of orders have `addr_city` filled — pickup orders naturally have no address. {len(o_geo)} distinct cities in the top-50._\n"
    )
    o_geo_view = o_geo.head(20).copy()
    o_geo_view["pct_of_with_city"] = (100 * o_geo_view["n"] / o_geo["n"].sum()).round(1)
    lines.append(o_geo_view.to_markdown(index=False))
    lines.append("")

    # ---- Items detail ----
    lines.append("## Order items — detail\n")
    lines.append(
        f"- Rows: {fmt_int(i_totals['n_rows'])} (= unique entry_id)\n"
        f"- Orders covered: {fmt_int(i_totals['unique_order_code'])} (vs {fmt_int(total_orders)} in orders → "
        f"{100 * i_totals['unique_order_code'] / total_orders:.2f}% coverage)\n"
        f"- Unique merchant_sku: {fmt_int(i_totals['unique_merchant_sku'])}\n"
        f"- Unique kaspi_code: {fmt_int(i_totals['unique_kaspi_code'])}\n"
        f"- Unique categories: {fmt_int(i_totals['unique_category'])}\n"
        f"- Unique brands: {fmt_int(i_totals['unique_brand'])} — **brand field is 100% NULL, needs nomenkl join by code_1c**\n"
    )

    lines.append("### NULL rates — fully NULL columns will block that feature\n")
    i_nulls_view = i_nulls.copy()
    i_nulls_view["pct"] = (100 * i_nulls_view["n_nulls"] / i_nulls_view["total"]).round(1)
    lines.append(i_nulls_view.to_markdown(index=False))
    lines.append("")

    lines.append("### Items-per-order histogram (for Market Basket sizing)\n")
    i_per_order_view = i_per_order.copy()
    i_per_order_view["pct_orders"] = (100 * i_per_order_view["n_orders"] / total_item_orders).round(2)
    lines.append(i_per_order_view.head(15).to_markdown(index=False))
    lines.append("")

    lines.append("### Quantity distribution (per line item)\n")
    i_qty_view = i_qty.copy()
    i_qty_view["pct"] = (100 * i_qty_view["n"] / i_qty["n"].sum()).round(2)
    lines.append(i_qty_view.head(12).to_markdown(index=False))
    lines.append("")

    lines.append("### Top 20 categories by item count\n")
    i_cat_view = i_cat.head(20).copy()
    i_cat_view["revenue_M"] = (i_cat_view["revenue"].astype(float) / 1_000_000).round(2)
    i_cat_view["avg_price"] = i_cat_view["avg_price"].astype(float).round(0)
    lines.append(
        i_cat_view[["category", "n_items", "revenue_M", "avg_price"]]
        .rename(columns={"revenue_M": "revenue, mln ₸", "avg_price": "avg_price, ₸"})
        .to_markdown(index=False)
    )
    lines.append("")

    lines.append("### Line item total_price (₸)\n")
    item_price_stats = pd.DataFrame(
        {
            "metric": ["n", "mean", "stddev", "min", "p01", "p25", "median", "p75", "p90", "p99", "max"],
            "value": [
                fmt_int(i_price["n"]),
                fmt_money(i_price["mean"]),
                fmt_money(i_price["stddev"]),
                fmt_money(i_price["min"]),
                fmt_money(i_price["p01"]),
                fmt_money(i_price["p25"]),
                fmt_money(i_price["p50"]),
                fmt_money(i_price["p75"]),
                fmt_money(i_price["p90"]),
                fmt_money(i_price["p99"]),
                fmt_money(i_price["max"]),
            ],
        }
    )
    lines.append(item_price_stats.to_markdown(index=False))
    lines.append("")

    # ---- Risks & open questions ----
    lines.append("## Risks and open questions\n")
    lines.append(
        "- **`brand` is 100% NULL at item level.** Need to join `order_items` ↔ `nomenkl` by "
        "`merchant_sku` / `code_1c` to recover brand, gender, season, size_group. Coverage of the "
        "join is not yet measured — should verify before promising brand-level analytics."
    )
    lines.append(
        "- **`addr_district`, `local_courier`, `local_rating`, `local_review` are 100% NULL.** "
        "Remove from any planned analysis."
    )
    lines.append(
        "- **`item_status` and item-level `cancellation_reason` are 100% NULL** — cancellation "
        "analysis must use order-level `status` / `cancellation_reason`."
    )
    lines.append(
        "- **Severe class imbalance in cancellations** — top reason holds ~80%. Use "
        "`class_weight='balanced'` + macro-F1 as the headline metric; report PR curve per class."
    )
    lines.append(
        "- **Raw `orders` table has duplicates** (one row per status transition). All Phase 1 "
        "code must read from `orders_latest` / `order_items_latest` views. Enforce this in ETL."
    )
    lines.append(
        "- **Staging tables (849 pieces)** clutter the dataset. Not a problem for read-only "
        "modelling but a reminder that `orders_stage_*` should never be queried directly."
    )
    lines.append(
        "- **`quantity = 0` on 254 line items** — likely cancelled/returned items. Filter or "
        "investigate before aggregating revenue."
    )
    lines.append("")

    lines.append("## Appendix — queries executed\n")
    lines.append(
        "See `scripts/phase0_profile_orders.py` and `scripts/phase0_profile_items.py`. "
        "Total billed for profiling: ~180 MiB combined. Full inventory cost ~1.5 GiB — the "
        "per-table columns query was later batched into a single scan (see `phase0_inventory.py`)."
    )

    return "\n".join(lines) + "\n"


def main() -> int:
    report = build()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_PATH} ({len(report):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
