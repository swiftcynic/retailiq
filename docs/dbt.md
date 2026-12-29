# dbt models

The `dbt/` project builds the same four views as `sql/02_staging.sql` and `sql/03_features.sql`.

```
RAW.DAILY_SALES → STAGING.DAILY_SALES → MART.DAILY_DEMAND_FEATURES → MART.TRAINING_FEATURES
                                      → MART.WEEKLY_DEMAND
```

## Running it

```bash
python -m retailiq.local                          # DuckDB, no account needed

python -m pip install -e '.[dbt-snowflake]'
python -m retailiq.cli features --engine dbt      # Snowflake, using the settings in .env
```

Both run `dbt build`, which creates each view and tests it before building the next one.

## What the tests check

- Every item, store and day appears once, in staging and in the marts.
- Keys are never empty and sales are never negative.
- Every row in the training view has a full seven-day target.
- `features_do_not_see_the_future` recalculates the features and the target with plain date joins. If a window reads one day too far, the build fails.

## Why the Snowpark version is still here

`cli features` and `cli pipeline` use the Snowpark version by default. `tests/test_local_pipeline.py` translates that SQL to DuckDB and compares it with the dbt model row by row. If someone changes only one of them, the test fails.
