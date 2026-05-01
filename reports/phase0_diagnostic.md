# Phase 0 — Data Diagnostic (sanitised)

This is the public, aggregate-only version of the Phase 0 diagnostic. The
full version with internal identifiers lives in `reports/private/` and is
git-ignored.

## Source

A single BigQuery dataset that mirrors a Kaspi marketplace seller's order
feed. Two production tables are used downstream — both exposed via
`*_latest` views that deduplicate on the natural key:

| View | Rows | Period |
|---|---|---|
| `orders_latest` | 141 081 unique orders | 2023-12-07 → 2026-04-24 (~29 months, 870 days) |
| `order_items_latest` | 164 784 unique line items | same |

Auxiliary catalogues used: `nomenkl` (15 674 rows — brand / gender / season /
size group), `kaspiMain`, `stock`. The dataset also contains 849 daily
ingestion staging tables that are filtered out as noise.

## Quality

100 % non-null on every key field of `orders_latest`: `order_id`,
`order_code`, `creation_date`, `customer_id`, `total_price`,
`delivery_cost`, `payment_mode`, `state`, `status`, `pickup_point_id`.

Fully-empty columns (excluded from modelling): `addr_district`,
`local_courier`, `local_rating`, `local_review`,
`courier_transmission_planning_at`, `courier_transmission_at`,
`returned_to_warehouse`, `express`.

At line-item level: `category` 100 % filled, `brand` and `item_status`
100 % NULL — recovered via `nomenkl` join on `merchant_sku ↔ code_1c`
(43 % brand coverage on the merged set).

## Headline distributions

| Metric | Value |
|---|---|
| Unique customers | 110 045 |
| Repeat-buyer rate (≥2 orders) | 19.3 % (21 200 customers) |
| Multi-item baskets (≥2 items) | 12.3 % (17 411 orders) |
| Cancellation rate (status = `CANCELLED`) | 10.8 % |
| Most common cancel reason | `BUYER_CANCELLATION_HIMSELF` (~80 % of cancels) |
| Mean total_price | 3 332 ₸ |
| Median total_price | 2 160 ₸ |
| p95 total_price | 17 219 ₸ |
| Average orders / day | 162 |
| Max single-day orders | 675 |

Status mix: 86.2 % `COMPLETED`, 10.8 % `CANCELLED`, 2.5 % `RETURNED`,
0.5 % `ACCEPTED_BY_MERCHANT`, < 0.1 % other.

Delivery mode mix: 59 % Kaspi pickup, 21 % local courier, 19 % regional
to-door, 1 % non-Kaspi pickup. Payment: 77 % prepaid, 23 % credit.

## Feasibility checklist used to choose Phase 1 modules

| Module | Verdict | Reasoning |
|---|---|---|
| Demand forecast | ✅ build | 870 days, ~162 orders/day. Strong signal for tree-based models. |
| RFM + K-means | ⚠️ build with caveat | 110k customers; 19.3 % repeats vs 20 % target. Absolute count of 21k repeat buyers is enough for stable clusters. |
| Cancellation classifier | ⚠️ build with caveat | 15 009 cancels with reason; 6 reason classes have ≥50 samples. Top class holds ~80 % — class-weight handling required. |
| Market Basket Analysis | ❌ skip | Only 12.3 % of orders have ≥2 items. Apriori would yield sparse, uninteresting rules. |
| Churn / LTV | ❌ skip | 80 % of customers are one-time buyers — not enough repeat behaviour for a meaningful churn target. |

## Risks documented before Phase 1

- **Severe class imbalance in cancellations.** Top reason ~80 %; tail
  reasons too thin for a multi-class classifier — binary
  `is_cancelled` is the practical target.
- **`brand`, `item_status` and item-level `cancellation_reason`** are
  100 % NULL at the item level — `brand` recovered via the `nomenkl`
  join (~43 % coverage), the other two stay unused.
- **Raw `orders` table has duplicates** (one row per status transition).
  All Phase 1 code reads the deduplicated `orders_latest` view.
- **`quantity = 0` on 254 line items** — likely cancelled / returned items.
  Filtered out before revenue aggregation.
- **RFM segment as a cancellation feature is mildly leaky** — segments
  are computed on the full history including the same orders later
  predicted on. Mitigated by a chronological 80 / 20 train-test split.
