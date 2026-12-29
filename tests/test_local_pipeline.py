"""Run the real dbt models on sample data, with no Snowflake account."""
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import sqlglot

from retailiq import dashboard_data, dbt_runner, local
from retailiq.features import FEATURE_SQL, split_statements
from retailiq.sample_data import make_sample
from retailiq.transform import to_daily_sales


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    return folder, local.run(folder, demo_dir=folder / "demo")


def test_sample_is_repeatable_and_shaped_like_m5():
    first, calendar = make_sample(days=120)
    second, _ = make_sample(days=120)
    pd.testing.assert_frame_equal(first, second)
    assert len(to_daily_sales(first, calendar)) == 120 * len(first)


def test_every_stage_runs(finished_run):
    folder, result = finished_run
    assert result["series"] == 20
    assert result["evaluation"]["evaluation_rows"] == 80
    assert (pd.read_csv(folder / "forecasts.csv")["PREDICTED_UNITS"] >= 0).all()


def test_dbt_and_snowpark_sql_build_the_same_features(finished_run):
    """The features exist twice, in dbt and in sql/03. This keeps the two from drifting apart."""
    folder, _ = finished_run
    statement = split_statements(FEATURE_SQL.read_text())[0]
    query = statement[statement.index("WITH ordered"):]
    snowpark = sqlglot.transpile(query, read="snowflake", write="duckdb")[0]
    order = "ORDER BY ITEM_ID, STORE_ID, AS_OF_DATE"
    with duckdb.connect(str(folder / "retailiq.duckdb"), read_only=True) as conn:
        expected = conn.execute(f"SELECT * FROM ({snowpark}) {order}").df()
        actual = conn.execute(f"SELECT * FROM RETAILIQ.MART.DAILY_DEMAND_FEATURES {order}").df()
    assert len(actual) > 0
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_bad_rows_fail_the_dbt_tests(tmp_path):
    wide, calendar = make_sample(days=100)
    daily = to_daily_sales(wide, calendar)
    daily.loc[5, "UNITS_SOLD"] = -1
    path = tmp_path / "retailiq.duckdb"
    local.load_raw(path, daily)
    with pytest.raises(RuntimeError, match="dbt build failed"):
        dbt_runner.dbt_build("local", path)


def test_dashboard_reads_exported_demo_files(finished_run, monkeypatch):
    folder, result = finished_run
    monkeypatch.setattr(dashboard_data, "DEMO_DIR", folder / "demo")
    monkeypatch.setenv("RETAILIQ_MODE", "demo")
    batch = dashboard_data.get_runs().iloc[0]
    key = (batch["MODEL_VERSION"], batch["FORECAST_ORIGIN"])
    rows = dashboard_data.get_forecasts(*key)
    assert len(rows) == result["series"]
    history = dashboard_data.get_history(key[1], rows["ITEM_ID"][0], rows["STORE_ID"][0])
    assert len(history) == local.HISTORY_DAYS
    assert history["SALE_DATE"].max() == key[1]


@pytest.mark.parametrize("mode,account,demo", [("", "", True), ("", "abc", False),
                                               ("demo", "abc", True), ("snowflake", "", False)])
def test_demo_mode(monkeypatch, mode, account, demo):
    monkeypatch.setenv("RETAILIQ_MODE", mode)
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", account)
    assert dashboard_data.is_demo() is demo


def test_public_dashboard_opens(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("RETAILIQ_MODE", "demo")
    app = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.selectbox[1].select("CITY_1").run()
    app.selectbox[2].select("SAMPLE_MILK").run()
    assert not app.exception and not app.error
    assert [m.label for m in app.metric][1] == "Selected series"
    assert app.metric[1].value == "1"
