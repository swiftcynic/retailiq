"""Bounded read-only data access for the Streamlit dashboard.

With Snowflake settings present the dashboard queries the warehouse. Without them it reads
the small sample files in dashboard/demo, which is how the public version runs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

DEMO_DIR = Path(__file__).resolve().parents[2] / "dashboard" / "demo"


def is_demo() -> bool:
    """RETAILIQ_MODE=demo or =snowflake decides. Otherwise look for Snowflake settings."""
    mode = os.environ.get("RETAILIQ_MODE", "").lower()
    if mode not in {"", "demo", "snowflake"}:
        raise ValueError("RETAILIQ_MODE must be demo or snowflake")
    return mode == "demo" or (not mode and not os.environ.get("SNOWFLAKE_ACCOUNT"))


RUN_SQL = """
SELECT MODEL_VERSION, FORECAST_ORIGIN, MIN(FORECAST_START_DATE) AS FORECAST_START_DATE,
       MAX(FORECAST_END_DATE) AS FORECAST_END_DATE, COUNT(*) AS SERIES_COUNT,
       ROUND(SUM(PREDICTED_UNITS), 2) AS TOTAL_PREDICTED_UNITS
FROM RETAILIQ.MART.DEMAND_FORECASTS
GROUP BY MODEL_VERSION, FORECAST_ORIGIN
ORDER BY FORECAST_ORIGIN DESC, MODEL_VERSION DESC
LIMIT 30
"""

FORECAST_SQL = """
SELECT ITEM_ID, STORE_ID, MODEL_VERSION, FORECAST_ORIGIN,
       FORECAST_START_DATE, FORECAST_END_DATE, PREDICTED_UNITS
FROM RETAILIQ.MART.DEMAND_FORECASTS
WHERE MODEL_VERSION = %s AND FORECAST_ORIGIN = %s::DATE
ORDER BY STORE_ID, ITEM_ID
LIMIT 5000
"""

HISTORY_SQL = """
SELECT ITEM_ID, STORE_ID, SALE_DATE, UNITS_SOLD
FROM RETAILIQ.STAGING.DAILY_SALES
WHERE SALE_DATE >= DATEADD(day, -91, %s::DATE)
  AND SALE_DATE <= %s::DATE
  AND ITEM_ID = %s AND STORE_ID = %s
ORDER BY SALE_DATE
LIMIT 100
"""

METADATA_SQL = """
SELECT MODEL_VERSION, FORECAST_ORIGIN, TRAINING_CUTOFF,
       EVALUATION_WAPE, SERIES_COUNT, CREATED_AT
FROM RETAILIQ.MART.MODEL_RUNS
WHERE MODEL_VERSION = %s AND FORECAST_ORIGIN = %s::DATE
ORDER BY CREATED_AT DESC LIMIT 1
"""


def _read(query: str, params: tuple = ()) -> pd.DataFrame:
    from .snowflake_io import connect  # the public dashboard does not install the connector

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("USE WAREHOUSE RETAILIQ_WH")
            cur.execute(query, params)
            return cur.fetch_pandas_all()


def _demo_forecasts() -> pd.DataFrame:
    return pd.read_csv(DEMO_DIR / "forecasts.csv", dtype={"MODEL_VERSION": str})


def _demo_evaluation() -> dict:
    return json.loads((DEMO_DIR / "evaluation.json").read_text())


def get_runs() -> pd.DataFrame:
    if is_demo():
        return _demo_forecasts().groupby(["MODEL_VERSION", "FORECAST_ORIGIN"], as_index=False).agg(
            FORECAST_START_DATE=("FORECAST_START_DATE", "min"),
            FORECAST_END_DATE=("FORECAST_END_DATE", "max"),
            SERIES_COUNT=("ITEM_ID", "size"),
            TOTAL_PREDICTED_UNITS=("PREDICTED_UNITS", "sum"))
    return _read(RUN_SQL)


def get_forecasts(model_version: str, forecast_origin: str) -> pd.DataFrame:
    if is_demo():
        rows = _demo_forecasts()
        return rows[(rows["MODEL_VERSION"] == model_version)
                    & (rows["FORECAST_ORIGIN"] == forecast_origin)].reset_index(drop=True)
    return _read(FORECAST_SQL, (model_version, forecast_origin))


def get_history(origin: str, item_id: str, store_id: str) -> pd.DataFrame:
    if is_demo():
        rows = pd.read_csv(DEMO_DIR / "history.csv")
        return rows[(rows["ITEM_ID"] == item_id) & (rows["STORE_ID"] == store_id)
                    & (rows["SALE_DATE"] <= origin)].reset_index(drop=True)
    return _read(HISTORY_SQL, (origin, origin, item_id, store_id))


def get_metadata(model_version: str, forecast_origin: str) -> pd.DataFrame:
    if is_demo():
        evaluation = _demo_evaluation()
        return pd.DataFrame([{"MODEL_VERSION": model_version, "FORECAST_ORIGIN": forecast_origin,
                              "TRAINING_CUTOFF": evaluation["last_training_origin"],
                              "EVALUATION_WAPE": evaluation["xgboost"]["wape"]}])
    return _read(METADATA_SQL, (model_version, forecast_origin))
