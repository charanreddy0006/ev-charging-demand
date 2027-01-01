# ev-charging-demand

Short-term **energy load (kWh)** and **station occupancy** forecasting for public EV charging networks—built end-to-end as a reproducible Data Engineering & ML pipeline.

## Problem Statement

Public EV charging demand spikes sharply around commute windows, weekdays vs. weekends, and overlapping charging sessions. Simple hourly averages smooth out peak load and underestimate demand during high-utilization hours, making grid load balancing, tariff planning, and charger capacity allocation unreliable.

This project transforms irregular raw session logs (`start_time`, `end_time`, `energy_kwh`) into validated hourly station-level time series, leakage-free forecasts, uncertainty intervals (`p10`, `p50`, `p90`), and a deployable FastAPI inference service.

## Architecture & Pipeline

1. **Ingestion & Validation (`src/ev_demand/data_loader.py`)**
   - Reads raw CSV or Parquet EV charging session logs.
   - Enforces required schema (`session_id`, `station_id`, `start_time`, `end_time`, `energy_kwh`).
   - Parses UTC timestamps, coerces numeric energy values, removes nulls and duplicate `session_id` entries, and filters physically impossible records (`0 < duration <= 72h`, `0 < energy_kwh <= 500 kWh`).
   - Returns a sorted, cleaned DataFrame alongside a structured `ValidationReport`.
2. **Hourly Aggregation & Data Quality (Upcoming — Day 3)**
   - Converts overlapping start/stop sessions into continuous hourly station-level energy load and occupancy series.
3. **Feature Engineering & Splits (Upcoming — Day 5)**
   - Leakage-free chronological train/validation/test splits with calendar, cyclical, lag, and rolling demand features.
4. **Modeling & Evaluation (Upcoming — Days 6–9)**
   - Benchmarks naive and seasonal-naive baselines against Ridge regression and LightGBM / XGBoost horizon models.
   - Evaluates MAE, RMSE, peak-hour error, and quantile intervals (`p10`, `p50`, `p90`), plus residual diagnostics by station.
5. **Serving, Monitoring & CI (Upcoming — Days 10–14)**
   - Joblib artifact serialization, FastAPI `/health` and `/forecast` endpoints, drift monitoring, Docker packaging, and GitHub Actions (`ruff` + `pytest`).

## Quick Usage (Current Modules)

```python
from ev_demand.data_loader import load_and_validate_sessions

cleaned_df, report = load_and_validate_sessions("data/raw/sessions.csv")
print(report)
# ValidationReport(raw_rows=..., valid_rows=..., dropped_nulls=..., ...)
print(cleaned_df.head())
```

## Repository Structure

```text
ev-charging-demand/
├── src/
│   └── ev_demand/
│       ├── __init__.py       # Package metadata & version
│       └── data_loader.py    # Raw session loader, schema checks & physical bounds
│       └── aggregation.py    # Hourly demand aggregation & quality report
│   │   └── eda.py            # EDA summary helpers & demand plotting
│   │   └── features.py       # Calendar/lag features & chronological split
│   │   └── baselines.py      # Naive, seasonal-naive & Ridge regression baselines
│   │   └── models.py         # LightGBM forecasting model & optional MLflow
│   │   └── quantiles.py      # Quantile forecasting & peak-hour error audit
│   │   └── diagnostics.py    # Feature importance & residual error diagnostics
├── tests/
│   └── test_data_loader.py   # Unit tests for loader & validation logic
│   └── test_aggregation.py   # Unit tests for hourly aggregation & quality report
│   └── test_eda.py           # Unit tests for EDA summaries & plots
│   └── test_features.py      # Unit tests for leakage-free features & split
│   └── test_baselines.py     # Unit tests for naive & Ridge baselines
│   └── test_models.py      # Unit tests for LightGBM forecasting model
│   └── test_quantiles.py   # Unit tests for quantile forecasting & peak audit
│   └── test_diagnostics.py # Unit tests for feature importance & diagnostics
├── .gitignore                # Python, data, model artifact & IDE ignores
├── pyproject.toml            # Dependencies, ruff & pytest configuration
└── README.md                 # Project documentation & build roadmap
```

Planned additions over the remaining days: `configs/`, `data/{raw,processed}/`, `notebooks/`, `reports/figures/`, and `.github/workflows/`.

## Setup & Testing

```bash
git clone https://github.com/charanreddy0006/ev-charging-demand.git
cd ev-charging-demand
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -e ".[dev]"
pytest -v
ruff check .
```

## 15-Day Build Schedule (Dec 17 – Dec 31, 2026)

| Day | Date | Deliverable | Status |
|-----|------|-------------|--------|
| 1 | Dec 17 | Repo scaffold, `pyproject.toml`, `.gitignore`, README baseline | Done |
| 2 | Dec 18 | Public EV charging session loader & raw schema validation | Done |
| 3 | Dec 19 | Session-to-hourly demand aggregation & data quality report | Done |
| 4 | Dec 20 | Exploratory analysis notebook & saved demand plots | Done |
| 5 | Dec 21 | Leakage-free time-series split & calendar/lag feature module | Done |
| 6 | Dec 22 | Naive, seasonal-naive, and Ridge regression baselines | Done |
| 7 | Dec 23 | LightGBM / XGBoost horizon models with MLflow tracking | Done  
| 8 | Dec 24 | Quantile forecasting (`p10`, `p50`, `p90`) & peak-hour error audit | Done |
| 9 | Dec 25 | Feature importance & residual error analysis by station | Done |
| 10 | Dec 26 | Model artifact serialization & inference pipeline | Planned |
| 11 | Dec 27 | FastAPI forecast endpoint (`/health`, `/forecast`) | Planned |
| 12 | Dec 28 | Drift & forecast-error monitoring script | Planned |
| 13 | Dec 29 | Full `pytest` unit & integration test suite | Planned |
| 14 | Dec 30 | Dockerfile & GitHub Actions CI (`ruff` + `pytest`) | Planned |
| 15 | Dec 31 | Final README benchmarks, usage examples & `v1.0.0` tag | Planned |

## Tech Stack

- **Data & ML:** Python 3.11+, Pandas, NumPy, scikit-learn, LightGBM, Matplotlib
- **API & Serialization:** FastAPI, Uvicorn, Pydantic, Joblib, PyYAML
- **Quality & Tooling:** pytest, httpx, Ruff, Jupyter

## Status

Active build in progress (**Day 9 / 15** complete).
