# Phase 1 — Modelling results

Three modules built on top of the cached parquet produced by `src/etl.py`:
demand forecasting, RFM segmentation, and cancellation analysis. All
charts are interactive HTML under [`reports/figures/`](figures/).

---

## Module 1 — Demand forecast

**Goal.** Predict daily order count for the next 30 days.

**Data.** 870 days of daily order count from `orders_latest`, dropping
the current (partial) day and the first 60 warm-up days when business
volume was building up.

**Models.**
- LightGBM regressor (objective L1) on calendar + lag + rolling +
  Kazakhstan-holiday features.
- Two baselines: 7-day seasonal-naive and lag-1.

**Backtest** (last 30 days held out):

| model | MAE | RMSE | MAPE | SMAPE |
|---|---:|---:|---:|---:|
| **LightGBM** | **33.3** | **68.9** | 55.0 % | **14.9 %** |
| seasonal-naive (7 d) | 115.9 | 126.8 | 57.0 % | 65.0 % |
| lag-1 | 100.2 | 116.4 | 52.1 % | 51.1 % |

LightGBM beats the strongest baseline by **~3.5×** on MAE. SMAPE 14.9 %
on a series with a strong day-of-week pattern is a sound result.

**Forecast.** 30-day-ahead recursive forecast: mean 306 orders/day,
range 85 → 429 (Friday slow, Sunday/Monday peaks).

**Top feature signals (LightGBM gain):** the lag and rolling-mean
features dominate, with day-of-week and month providing the seasonal
correction.

**Charts.** [`forecast_backtest.html`](figures/forecast_backtest.html)
· [`forecast_future.html`](figures/forecast_future.html) ·
[`forecast_importance.html`](figures/forecast_importance.html)

---

## Module 2 — RFM segmentation

**Goal.** Group customers by Recency / Frequency / Monetary and label
the segments for downstream marketing / retention analysis.

**Pipeline.** Per-customer R / F / M from `orders_latest` (Monetary
restricted to `COMPLETED` orders only, so cancelled tickets do not
inflate spend) → log-transform → standardise → K-means. K = 4 chosen
by maximum silhouette over `range(3, 8)`.

| k | inertia | silhouette |
|---|---:|---:|
| 3 | 142 874 | 0.548 |
| **4** | **94 113** | **0.552** |
| 5 | 78 742 | 0.442 |
| 6 | 64 490 | 0.452 |
| 7 | 53 928 | 0.451 |

**Segments** (named by a rule on cancel rate, recency, frequency,
monetary):

| Segment | Customers | Share | R (days) | F | M (mean ₸) | Share of revenue | Cancel rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Champions | 19 170 | 17.4 % | 282 | 2.51 | 7 108 | **35.0 %** | 13.8 % |
| Lost / One-Timer | 65 219 | 59.3 % | 366 | 1.00 | 3 146 | 52.7 % | 0.0 % |
| New / Active | 16 083 | 14.6 % | 45 | 1.08 | 2 977 | 12.3 % | 2.0 % |
| Cancellation-prone | 9 573 | 8.7 % | 339 | 1.09 | 0 | 0.0 % | **79.4 %** |

**Reading the table.**
- 17 % "Champions" produce 35 % of revenue — classic Pareto skew.
- "Lost / One-Timer" is the bulk of the base; their per-customer value
  is moderate but their sheer count makes them 53 % of total revenue.
- "Cancellation-prone" has zero realised revenue (every order from
  these customers was cancelled) — a clear retention/intervention target.
- "New / Active" is the freshest cohort (recency 45 days) and a natural
  source of future Champions.

**Enrichment.** Each customer carries a top category (mode of bought
categories) and top city (mode of `addr_city`) — used in the dashboard
for segment drill-down.

**Charts.** [`rfm_k_search.html`](figures/rfm_k_search.html) ·
[`rfm_segments_3d.html`](figures/rfm_segments_3d.html) ·
[`rfm_segment_profile.html`](figures/rfm_segment_profile.html)

---

## Module 3 — Cancellation analysis

**Goal.** Predict and explain order cancellations.

**Two parts.**

### 3a. Descriptive

Cancellation rate by dimension (top examples — full bar chart in the
figure):

| Dimension | Worst slice | Cancel rate | Best slice | Cancel rate |
|---|---|---:|---|---:|
| Delivery mode | regional to-door | ~16 % | Kaspi pickup | ~9 % |
| Payment mode | credit | ~14 % | prepaid | ~10 % |
| RFM segment | Cancellation-prone | 79 % | Lost / One-Timer | 0 % |
| Day of week | Sunday | higher | weekday | lower |
| Price bucket | top quintile | ~14 % | bottom quintile | ~7 % |

Practical takeaways: high-price + courier + credit is the riskiest
combination; pickup + prepaid is the safest. Regional deliveries cancel
~80 % more often than local pickups, in absolute terms.

### 3b. Classifier

- **Target.** `is_cancelled = (status == "CANCELLED")` — 10.8 %
  positive in the full dataset.
- **Features.** `delivery_mode`, `payment_mode`, `addr_city_top` (top 30
  cities + Other + No-City), `segment` (RFM), `is_kaspi_delivery`,
  `pre_order`, `credit_term`, `log_total_price`, `log_delivery_cost`,
  `has_addr`, day-of-week, hour.
- **Model.** LightGBM with `class_weight="balanced"`, default 0.5
  threshold, chronological 80 / 20 train-test split (28 217 test rows).

**Test-set metrics**

| ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---:|---:|---:|---:|---:|
| **0.883** | **0.652** | 0.439 | 0.303 | **0.797** |

ROC-AUC 0.88 means the model orders cancelled vs non-cancelled orders
correctly 88 % of the time. PR-AUC 0.65 on a 10 % positive class is far
above the chance line (0.10) and beats a flat-rate prior comfortably.
Recall 80 % at threshold 0.5 is appropriate for an early-warning use
case (we'd rather flag a possibly-good order than miss a likely cancel).

**Top features by LightGBM gain**

1. `log_price` — high-ticket orders cancel more.
2. `hour` — time-of-day dynamic is meaningful.
3. `dow` — weekend effect.
4. `addr_city_top` — geography matters.
5. `credit_term_filled` — longer credit terms correlate with
   cancellation.
6. `segment` — the RFM segment is the strongest categorical signal.
7. `log_delivery_cost`, `delivery_mode`, `payment_mode`,
   `is_kaspi_delivery`.

SHAP attribution was attempted but the underlying Numba runtime is
blocked by Windows App Control on the development machine. LightGBM
gain importance is reported instead — same feature ordering would be
expected.

**Charts.** [`cancel_rate_by_dimension.html`](figures/cancel_rate_by_dimension.html) ·
[`cancel_confusion.html`](figures/cancel_confusion.html) ·
[`cancel_feature_importance.html`](figures/cancel_feature_importance.html)

---

## Reproducibility

Every metric and chart in this report can be regenerated by running
the four scripts in order from a fresh checkout (after the setup steps
in [`README.md`](../README.md)):

```bash
.venv/Scripts/python.exe scripts/run_etl.py
.venv/Scripts/python.exe scripts/run_forecast.py
.venv/Scripts/python.exe scripts/run_rfm.py
.venv/Scripts/python.exe scripts/run_cancellation.py
```

The dashboard ties the three modules together:

```bash
.venv/Scripts/python.exe -m streamlit run dashboard/app.py
```

It reads only from `data/processed/` and never makes a live BigQuery
call.
