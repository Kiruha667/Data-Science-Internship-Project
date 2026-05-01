# Kaspi E-commerce DS Internship Project

End-to-end data-science pipeline on top of Kaspi marketplace order data
stored in BigQuery — Phase 0 data diagnostic followed by three modelling
modules and a Streamlit dashboard.

## Modules

| # | Module | Output | Headline result |
|---|---|---|---|
| 1 | **Demand forecast** — LightGBM with calendar / lag / rolling / Kazakhstan-holiday features. | 30-day daily-orders forecast + backtest. | MAE 33 vs 100–116 for naive baselines (~3.5× better). |
| 2 | **RFM segmentation** — log-transformed R/F/M, K-means with silhouette-picked k. | 4 named segments, enriched with top category and top city per customer. | 17 % "Champions" produce 35 % of revenue. |
| 3 | **Cancellation analysis** — descriptive funnel + LightGBM binary classifier. | Cancel-rate breakdown by every important dimension; classifier hold-out predictions. | ROC-AUC 0.88, PR-AUC 0.65 on a 10.8 % positive class. |

Reports:
[Phase 0 — data diagnostic](reports/phase0_diagnostic.md) ·
[Phase 1 — modelling results](reports/phase1_results.md).
Interactive figures live in [`reports/figures/`](reports/figures/).

## Setup

Prerequisites: Python 3.11+ (tested on 3.13), a BigQuery service account
JSON key with read-only roles (`roles/bigquery.dataViewer` +
`roles/bigquery.jobUser`).

```bash
# 1. Create and activate a virtual environment (Windows / Git Bash)
py -3 -m venv .venv
source .venv/Scripts/activate     # or: .venv\Scripts\activate on cmd/PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
#    Then edit .env:
#      BIGQUERY_PROJECT_ID            — GCP project id
#      GOOGLE_APPLICATION_CREDENTIALS — path to the service account JSON

# 4. Smoke-test the BigQuery connection
.venv/Scripts/python.exe scripts/smoke_test_bq.py
```

## Running the pipeline

Each script is idempotent and reads only from `data/processed/*.parquet`
on subsequent runs (default cache TTL 24 h). Pass `--force` to refresh
from BigQuery.

The commands below call the venv's Python directly so they work without
activating the venv first (handy on Windows PowerShell where the
`streamlit`/`python` shims are not on `PATH`).

```bash
# Pull orders / items / nomenkl from BigQuery and cache as parquet.
.venv/Scripts/python.exe scripts/run_etl.py

# Module 1 — demand forecast
.venv/Scripts/python.exe scripts/run_forecast.py

# Module 2 — RFM + K-means
.venv/Scripts/python.exe scripts/run_rfm.py

# Module 3 — cancellation EDA + classifier
.venv/Scripts/python.exe scripts/run_cancellation.py

# Streamlit dashboard (Overview · Forecast · Segments · Cancellations).
# Opens http://localhost:8501 in the default browser.
.venv/Scripts/python.exe -m streamlit run dashboard/app.py
```

If you'd rather activate the venv once and use bare commands:

```powershell
# PowerShell — may need: Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

Outputs land in:
- `data/processed/*.parquet` — model artefacts (git-ignored).
- `reports/figures/*.html` — interactive Plotly charts (committed).
- `reports/private/*.md` — unsanitised module reports (git-ignored).
- `reports/*.md` — sanitised public versions (committed).

## Project layout

```
project-root/
├── config/
│   └── config.yaml             # SQL templates + pipeline parameters
├── data/                       # raw/interim/processed parquet (git-ignored)
├── dashboard/
│   └── app.py                  # Streamlit entry point
├── reports/
│   ├── phase0_diagnostic.md    # sanitised data diagnostic
│   ├── phase1_results.md       # sanitised modelling results
│   ├── figures/                # interactive HTML charts
│   └── private/                # full reports (git-ignored)
├── scripts/                    # runnable entry points
│   ├── smoke_test_bq.py        # auth + dataset listing check
│   ├── phase0_inventory.py     # dataset/table/schema inventory
│   ├── phase0_render_inventory.py
│   ├── phase0_profile_orders.py
│   ├── phase0_profile_items.py
│   ├── phase0_build_diagnostic.py
│   ├── run_etl.py              # cache orders/items/nomenkl
│   ├── run_forecast.py         # train + backtest + 30-day forecast
│   ├── run_rfm.py              # RFM + K-means + segment naming
│   └── run_cancellation.py     # EDA + LightGBM + feature importance
└── src/
    ├── bigquery_client.py      # read-only BQ wrapper
    ├── etl.py                  # cached loaders + derived views
    └── models/
        ├── forecast.py
        ├── rfm.py
        └── cancellation.py
```

## Security and privacy

- `.env` and any service account JSON key are git-ignored.
- `src/bigquery_client.py` rejects any non-`SELECT` statement before
  it reaches BigQuery, on top of the IAM read-only roles.
- Raw data, parquet outputs, and unsanitised reports never enter the
  repository. Only code, templates, sanitised aggregate reports, and
  HTML charts (no row-level detail) are committed.
- If a service-account key is ever pasted into a chat, commit, or
  screenshot, rotate it in GCP Console → IAM & Admin → Service Accounts.

## Notes on the development environment

- Tested on Python 3.13.5 (Windows 11). The default Python 3.13 wheel
  of `pyarrow 24` fails to load its DLL on this machine; `requirements.txt`
  pins `pyarrow>=18.1,<19` which is verified to work.
- Matplotlib's `_backend_agg` and Numba's `_typeconv` DLLs are blocked
  by Windows App Control on the development machine. All charts are
  generated with Plotly (HTML output, no native binary) and SHAP
  attribution falls back to LightGBM's gain importance.
