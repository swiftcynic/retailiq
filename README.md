# RetailIQ

**Seven-day retail demand forecasting on Snowflake, with XGBoost, MLflow and a Streamlit dashboard.**

RetailIQ takes raw daily sales from the [M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) dataset (Walmart, 2011–2016), loads it into Snowflake, builds leakage-safe time-series features in the warehouse, trains an XGBoost model locally, and writes forecasts for the next seven days back to Snowflake. A Streamlit dashboard sits on top so you can explore forecasts per store and product, compare them with recent sales, and run a simple "how much should I reorder?" scenario.

It is built as an end-to-end portfolio project: the focus is on doing each stage *correctly* (no data leakage, idempotent loads, reproducible model versions, honest baselines) and *cheaply* (it runs on a free Snowflake trial).

![Tests](https://github.com/swiftcynic/retailiq/actions/workflows/tests.yml/badge.svg)
![Pipeline](https://github.com/swiftcynic/retailiq/actions/workflows/pipeline.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Snowflake](https://img.shields.io/badge/Snowflake-Snowpark-29B5E8)
![dbt](https://img.shields.io/badge/transformations-dbt-FF694B)
![XGBoost](https://img.shields.io/badge/model-XGBoost-orange)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B)

---

## What it does

For every product in every store, RetailIQ answers one question:

> *Given everything we knew at the end of today, how many units will this product sell over the next seven days?*

Then it helps you act on the answer:

- **Forecast** next-week demand per item-store series and store it in Snowflake with the exact model version that produced it.
- **Benchmark** the model against a simple baseline (last 7 days × 7) so you can see whether the ML actually helps.
- **Explain** which features drive the forecast, using XGBoost importance and TreeSHAP.
- **Simulate** replenishment: plug in hypothetical stock, lead time and safety days to get a suggested order quantity.

## Try it without Snowflake

This runs every stage on your machine in under a minute. [DuckDB](https://duckdb.org) stands in for Snowflake and the sales are made up, so you need no accounts and no downloads.

```bash
git clone https://github.com/swiftcynic/retailiq.git
cd retailiq
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[local]'

python -m retailiq.local           # sample sales → dbt models and tests → XGBoost → forecasts
RETAILIQ_MODE=demo streamlit run dashboard/app.py
```

If you have the M5 files, `python -m retailiq.local --data-dir data` runs the same thing on them.

## How it works

```mermaid
flowchart LR
    A[M5 CSVs<br/>wide format] -->|ingest<br/>wide → long, batched| B[(RAW.DAILY_SALES)]
    B --> C[(STAGING.DAILY_SALES<br/>view)]
    C -->|quality gates| C
    C -->|features<br/>Snowpark SQL| D[(MART.DAILY_DEMAND_FEATURES<br/>MART.TRAINING_FEATURES)]
    D -->|train<br/>local XGBoost| E[artifacts/<br/>model + evaluation]
    E -->|predict<br/>latest origin| F[(MART.DEMAND_FORECASTS<br/>MART.MODEL_RUNS)]
    E -.-> G[MLflow<br/>tracking + registry]
    E -.-> H[Backtests + SHAP]
    F --> I[Streamlit dashboard]
```

### 1. Ingestion — `cli ingest`
M5 ships sales as one wide row per product with columns `d_1 … d_1913`. `transform.py` melts that into one row per item, store and date, joins the real calendar date, and rejects anything suspicious (missing dates, negative or fractional units, duplicates). Data is loaded in small batches through a temporary table, and each batch *replaces* the rows for its series inside a transaction, so re-running an ingest never creates duplicates.

### 2. Quality gates — `cli quality`
Before anything is trained, a read-only check runs inside Snowflake: no empty tables, no null keys, no negative sales, and exactly one row per item-store-date.

### 3. Feature engineering — `cli features`
`sql/03_features.sql` is executed through **Snowpark**, so the heavy lifting stays in the warehouse. Each row is a *forecast origin*: an item-store at the end of a completed sales day. Features look only backwards:

| Feature | Meaning |
|---|---|
| `LAG_1`, `LAG_7`, `LAG_14`, `LAG_28` | Units sold 1, 7, 14 and 28 days earlier |
| `AVG_7`, `AVG_28` | Rolling mean over the last 7 and 28 days |
| `STDDEV_28` | Rolling volatility over the last 28 days |
| `DAY_OF_WEEK`, `MONTH_OF_YEAR` | Calendar seasonality |
| `ITEM_ID`, `STORE_ID` | One-hot encoded identity |

The same features also exist as **dbt models** in [`dbt/`](dbt/), with 19 data tests. One of those tests recalculates the features with plain date joins and fails if any feature has seen a future day. Build them with `cli features --engine dbt`. A unit test compares both versions row by row, so they cannot drift apart. See [the dbt notes](docs/dbt.md).

The target, `TARGET_NEXT_7D`, is the total units sold over the **following** seven days. A row only becomes trainable when all seven future days exist and at least 28 consecutive days of history are behind it.

### 4. Training — `cli train`
The feature mart is pulled down once and an XGBoost pipeline is trained **on your machine** (no Snowflake ML compute). The split is strictly chronological: the four most recent weekly origins are held out, and training stops seven days before the first one so no training label overlaps the test window. Results are reported as MAE, RMSE and **WAPE**, next to the naive `7 × AVG_7` baseline and the percentage improvement.

### 5. Batch inference — `cli predict`
The saved model scores the most recent origin for every series. The model version is the first 16 characters of the model file's SHA-256, so every forecast row is traceable to an exact artifact. Forecasts and run metadata are written with `MERGE` inside one transaction, so re-running the same model on the same date updates rows instead of duplicating them.

### 6. Orchestration — `cli pipeline`
Runs quality → features → train → predict in order, writes a JSON run report to `artifacts/pipeline_runs/`, and **always suspends the warehouse**, even on failure, so you don't burn trial credits.

### 7. Evaluation and explainability
- **Rolling backtest** (`retailiq.backtest`): retrains the model at each of N weekly origins using only labels that were fully known at that point (expanding window). It snapshots Snowflake once, then every rerun is offline.
- **TreeSHAP** (`retailiq.shap_report`): per-feature contributions in units, with an additivity check proving contributions sum to the prediction.
- **Feature importance** (`retailiq.explain`) and **MLflow** (`retailiq.register_model`): logs metrics, charts and the full preprocessing + model pipeline to a local MLflow registry as `RetailIQ-Demand-XGBoost`.

### 8. Dashboard — `streamlit run dashboard/app.py`
Three tabs, reading from Snowflake with a 5-minute cache. Without Snowflake settings, the app shows sample data from `dashboard/demo/` and says so at the top.
- **Demand forecasts**: filter by forecast batch, store and product; download as CSV; for a single series, see the last 13 weeks of actual sales next to the forecast.
- **Inventory simulation**: enter hypothetical on-hand stock, incoming units, lead time, safety days and backorders. The suggested order is `max(0, ceil(lead-time demand + safety stock − inventory position))`.
- **Model performance**: the WAPE and training cutoff stored with the batch, plus the local baseline vs XGBoost comparison.

## Getting started

### Prerequisites
- **Python 3.11** (3.10+ works).
- A **Snowflake account**. A free [trial](https://signup.snowflake.com/) is enough; the project creates an X-Small warehouse that auto-suspends after 60 seconds. Your role needs permission to create a database and a warehouse.
- The **M5 data** from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (requires a Kaggle login and accepting the competition rules). You only need `sales_train_validation.csv` and `calendar.csv`.

### 1. Clone and install

```bash
git clone https://github.com/swiftcynic/retailiq.git
cd retailiq

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python -m pip install matplotlib mlflow   # for explainability, backtests and MLflow
```

### 2. Add your data and credentials

```bash
# put the two Kaggle files here
data/sales_train_validation.csv
data/calendar.csv

cp .env.example .env               # Windows: copy .env.example .env
```

Edit `.env`:

```ini
SNOWFLAKE_ACCOUNT=your_account_identifier   # e.g. abc12345.ap-southeast-2 (not the full URL)
SNOWFLAKE_USER=your_login_name
# SNOWFLAKE_PASSWORD=                        # leave out to sign in through your browser
# SNOWFLAKE_ROLE=ACCOUNTADMIN                # a role that can create databases and warehouses
```

`.env` is gitignored. Never commit it.

### 3. Build the warehouse and load data

```bash
python -m retailiq.cli setup                          # database, schemas, warehouse, tables, views
python -m retailiq.cli ingest --series 25 --batch-size 10
python -m retailiq.cli check                          # row count, series count, date range
```

`--series 25` loads the first 25 item-store series (about 47,825 daily rows). Start small; raise it once everything works.

### 4. Train, forecast and look at the results

```bash
python -m retailiq.cli pipeline        # quality → features → train → predict → suspend
streamlit run dashboard/app.py         # opens at http://localhost:8501
```

Or run the steps one at a time with `quality`, `features`, `train` and `predict`. When you're done, stop Streamlit and suspend the warehouse:

```bash
python -m retailiq.cli suspend
```

### 5. Optional: backtests, SHAP and MLflow

```bash
python -m retailiq.backtest --fetch --folds 8   # one Snowflake read, then offline
python -m retailiq.shap_report
python -m retailiq.register_model               # logs + registers the model locally

mlflow ui --backend-store-uri "sqlite:///$(pwd)/artifacts/mlflow/mlflow.db"
```

### Run the tests

```bash
pytest -q
```

All tests run offline with no Snowflake credentials. Install the extras they need with `pip install -e '.[dev,local]'`.

GitHub Actions runs two workflows on every push:

- **Tests** checks the code with Ruff and runs the test suite.
- **Pipeline** runs every stage on sample data. It also runs every Monday morning (Sydney time), to catch problems caused by new package versions.

Neither one connects to Snowflake.

## Command reference

| Command | What it does | Uses Snowflake |
|---|---|---|
| `python -m retailiq.cli setup` | Creates database, schemas, warehouse, tables and views | Yes |
| `python -m retailiq.cli ingest` | Loads M5 CSVs in idempotent batches | Yes |
| `python -m retailiq.cli check` | Prints row count, series count, date range | Yes |
| `python -m retailiq.cli quality` | Runs data-quality gates | Yes |
| `python -m retailiq.cli features` | Builds feature views with Snowpark | Yes |
| `python -m retailiq.cli features --engine dbt` | Builds the same views with dbt and runs its data tests | Yes |
| `python -m retailiq.local` | Runs every stage on DuckDB with sample or M5 data | No |
| `python -m retailiq.cli train` | Trains XGBoost locally and evaluates against the baseline | Reads once |
| `python -m retailiq.cli predict` | Writes next-7-day forecasts to Snowflake | Yes |
| `python -m retailiq.cli pipeline [--track-mlflow]` | Runs quality → features → train → predict, then suspends | Yes |
| `python -m retailiq.cli suspend` | Suspends `RETAILIQ_WH` | Yes |
| `python -m retailiq.backtest [--fetch] [--folds N]` | Rolling-origin backtest | Only with `--fetch` |
| `python -m retailiq.shap_report` | TreeSHAP report on the last backtest model | No |
| `python -m retailiq.explain` | Feature-importance chart for the saved model | No |
| `python -m retailiq.register_model` | Registers the model in local MLflow | No |

## Project structure

```
retailiq/
├── sql/
│   ├── 01_setup.sql          # database, schemas, warehouse, raw tables
│   ├── 02_staging.sql        # staging and weekly demand views
│   ├── 03_features.sql       # lag / rolling features and 7-day target
│   └── 04_predictions.sql    # forecast and model-run tables
├── src/retailiq/
│   ├── cli.py                # single entry point for every pipeline step
│   ├── transform.py          # wide → long M5 reshaping and validation
│   ├── snowflake_io.py       # connection, SQL runner, idempotent batch loads
│   ├── quality.py            # in-warehouse data-quality gates
│   ├── features.py           # Snowpark feature view creation
│   ├── model.py              # preprocessing, chronological split, XGBoost, metrics
│   ├── predict.py            # batch scoring and transactional MERGE into Snowflake
│   ├── pipeline.py           # orchestration with run reports and auto-suspend
│   ├── backtest.py           # expanding-window rolling backtest
│   ├── shap_report.py        # TreeSHAP contributions
│   ├── explain.py            # feature importance chart
│   ├── tracking.py           # MLflow run logging
│   ├── register_model.py     # MLflow model registry
│   ├── inventory.py          # replenishment order calculator
│   ├── dashboard_data.py     # bounded read-only queries for the dashboard
│   ├── local.py              # every stage on DuckDB, without Snowflake
│   ├── sample_data.py        # made-up sales in the M5 layout
│   ├── dbt_runner.py         # runs dbt against Snowflake or DuckDB
│   └── warehouse.py          # safe warehouse suspension
├── dbt/                      # the same features as dbt models, with data tests
├── dashboard/
│   ├── app.py                # Streamlit app
│   ├── demo/                 # sample files for the public version
│   └── requirements.txt      # the few packages the public version needs
├── tests/                    # offline unit tests
├── docs/                     # deeper notes for each stage
└── .github/workflows/        # tests on every push, sample pipeline on every push and weekly
```

Each stage has a longer write-up in [`docs/`](docs/): [features](docs/feature_engineering.md), [dbt](docs/dbt.md), [training](docs/model_training.md), [batch inference](docs/batch_inference.md), [dashboard](docs/dashboard.md), [pipeline](docs/production_pipeline.md), [model registry](docs/model_registry.md) and [backtesting + SHAP](docs/backtesting_shap.md).

## Design decisions

- **No leakage, by construction.** Features use only past rows, labels need seven fully observed future days, and every split is by date with a seven-day purge gap. There is no random shuffling anywhere.
- **Warehouse for data, laptop for ML.** Snowflake does the joins and window functions; training runs locally so it costs no Snowflake ML credits.
- **Idempotent everywhere.** Re-running ingest replaces series, re-running predict merges on model version + origin + series.
- **Traceable models.** Every forecast row carries the hash of the model file that produced it.
- **Cost guardrails.** X-Small warehouse, 60-second auto-suspend, cached dashboard queries, offline backtests and a pipeline that always suspends.

## Limitations

- M5 ends in **April 2016**, so forecasts are historical, not today's demand.
- M5 has no inventory data. The replenishment tab is a **what-if scenario** with a simple coverage policy, not an optimised or probabilistic one.
- The default 25 series prove the pipeline works but aren't a representative benchmark. The naive baseline can beat XGBoost on small samples, and the project reports that honestly.
- The model predicts a seven-day total, not individual days.
- The scheduled run uses sample data. Nothing runs against Snowflake on a schedule, which protects the trial credits.
- The sample data only proves that the code works. Its error figures say nothing about real shops.
- Joblib model files are pickles. Only load models you trained yourself.

## Roadmap

- Price and event features from `sell_prices.csv` and the M5 calendar
- Scaling beyond the 25-series pilot with a materialised, incremental feature table
- Date-continuity and volume-drift quality checks
- Probabilistic forecasts for real stockout risk

## Author

**Dhruv Salot** · [GitHub](https://github.com/swiftcynic) · [LinkedIn](https://www.linkedin.com/in/dhruvsalot)
