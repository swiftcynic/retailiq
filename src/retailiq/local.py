"""Run every stage on this machine, with DuckDB standing in for Snowflake.

    python -m retailiq.local                      # made-up sample data
    python -m retailiq.local --data-dir data      # the real M5 files, if you have them
    python -m retailiq.local --export-demo        # also refresh the public dashboard's files

GitHub Actions runs the first form on every push and once a week.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import pandas as pd

from .dbt_runner import dbt_build
from .model import QUERY, train
from .predict import FORECAST_QUERY, file_hash, forecast_frame
from .sample_data import make_sample
from .transform import to_daily_sales

DEMO_DIR = Path(__file__).resolve().parents[2] / "dashboard" / "demo"
HISTORY_DAYS = 91  # the 13 weeks that the dashboard charts


def load_raw(db_path: Path, daily: pd.DataFrame) -> None:
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS RAW")
        conn.register("batch", daily)
        conn.execute("""
            CREATE OR REPLACE TABLE RAW.DAILY_SALES AS
            SELECT ITEM_ID, STORE_ID, DAY_KEY, CAST(SALE_DATE AS DATE) AS SALE_DATE,
                   CAST(UNITS_SOLD AS DECIMAL(12, 0)) AS UNITS_SOLD
            FROM batch
        """)


def read(db_path: Path, query: str) -> pd.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as conn:
        return conn.execute(query).df()


def export_demo(output: Path, forecasts: pd.DataFrame, daily: pd.DataFrame,
                evaluation: dict, source: str) -> None:
    """Write the small files that let the dashboard run without a warehouse."""
    output.mkdir(parents=True, exist_ok=True)
    origin = pd.Timestamp(forecasts["FORECAST_ORIGIN"].iloc[0])
    dates = pd.to_datetime(daily["SALE_DATE"])
    recent = daily[(dates > origin - pd.Timedelta(days=HISTORY_DAYS)) & (dates <= origin)]
    forecasts.drop(columns="RUN_ID").round({"PREDICTED_UNITS": 3}).to_csv(
        output / "forecasts.csv", index=False)
    recent[["ITEM_ID", "STORE_ID", "SALE_DATE", "UNITS_SOLD"]].to_csv(
        output / "history.csv", index=False)
    (output / "evaluation.json").write_text(
        json.dumps({**evaluation, "source": source}, indent=2) + "\n")


def run(work_dir: str | Path = "artifacts/local", data_dir: str | Path | None = None,
        series: int = 25, demo_dir: Path | None = None) -> dict:
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if data_dir is None:
        source = "sample"
        wide, calendar = make_sample()
    else:
        source = "m5"
        wide = pd.read_csv(Path(data_dir) / "sales_train_validation.csv", nrows=series)
        calendar = pd.read_csv(Path(data_dir) / "calendar.csv", usecols=["d", "date"])

    daily = to_daily_sales(wide, calendar)
    db_path = work / "retailiq.duckdb"
    load_raw(db_path, daily)
    dbt_build("local", db_path)

    evaluation = train(read(db_path, QUERY), output_dir=work)
    model_path = work / "demand_xgboost.joblib"
    version = file_hash(model_path)[:16]
    forecasts = forecast_frame(read(db_path, FORECAST_QUERY), joblib.load(model_path),
                               version, run_id="local")
    forecasts.to_csv(work / "forecasts.csv", index=False)
    if demo_dir is not None:
        export_demo(demo_dir, forecasts, daily, evaluation, source)
    return {"source": source, "daily_rows": len(daily), "series": len(forecasts),
            "forecast_origin": str(forecasts["FORECAST_ORIGIN"].iloc[0]),
            "model_version": version, "evaluation": evaluation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", help="Folder with the M5 files. Leave out to use sample data.")
    parser.add_argument("--series", type=int, default=25, help="M5 series to load")
    parser.add_argument("--work-dir", default="artifacts/local")
    parser.add_argument("--export-demo", action="store_true",
                        help="Refresh dashboard/demo (sample data only)")
    args = parser.parse_args()
    if args.export_demo and args.data_dir:
        # The M5 competition rules do not let us republish the sales history.
        parser.error("--export-demo only works with the sample data")
    result = run(args.work_dir, args.data_dir, args.series,
                 DEMO_DIR if args.export_demo else None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
