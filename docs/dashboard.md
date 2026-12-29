
# Milestone 5 — Streamlit Dashboard

## Files to add or replace

- NEW `dashboard/app.py`: Interactive Streamlit application
- NEW `src/retailiq/dashboard_data.py`: Snowflake read queries
- NEW `src/retailiq/inventory.py`: Hypothetical inventory calculator
- NEW `tests/test_inventory.py`: Inventory calculation tests
- UPDATE `pyproject.toml` and `requirements.txt`
- NEW `docs/dashboard.md`: Dashboard instructions

## Running the dashboard

From the project root:

```bash
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
streamlit run dashboard/app.py
```

Open the URL printed by Streamlit, typically:

http://localhost:8501

The Snowflake version requires:
- Existing `.env` Snowflake credentials
- A successful Milestone 4 prediction run
- Access to the RetailIQ Snowflake tables

## Putting the public version online

The public version reads `dashboard/demo/` and needs no secrets.

1. Sign in to https://share.streamlit.io with GitHub and choose to create an app.
2. Pick this repository, the `main` branch and `dashboard/app.py`.
3. In the advanced settings, choose Python 3.11, then deploy.

Do not add Snowflake settings there, because the app would then query your warehouse for every visitor.
To refresh the sample files, run `python -m retailiq.local --export-demo` and commit the result.

## Dashboard features

### 1. Demand Forecasts

- Filter by saved model run, store and product
- Download selected forecasts
- View historical weekly demand
- View predicted seven-day demand

### 2. Inventory Simulation

- Enter hypothetical available stock
- Configure supplier lead time
- Adjust safety stock coverage
- Calculate recommended replenishment quantities

The inventory figures are simulated, not actual retailer
inventory records.

### 3. Model Performance

- Display historical evaluation WAPE from Snowflake
- Compare baseline and XGBoost evaluation metrics
- Use local evaluation.json for additional metrics

## Cost management

Snowflake queries are cached for five minutes.

The app does not schedule automatic refreshes.

After using the dashboard:

1. Stop Streamlit with Ctrl+C.
2. Suspend the Snowflake warehouse:

```bash
python -m retailiq.cli suspend
```

## Limitations

- Forecasts use historical 2016 data.
- Inventory quantities are hypothetical.
- The model predicts seven-day totals, not individual days.
- The inventory calculator assumes uniform daily demand.
- The Snowflake version is intended for local execution and needs permission to
  read forecasts, model runs and historical sales.
