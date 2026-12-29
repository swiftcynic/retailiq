"""Made-up sales in the same wide layout as M5, for runs that cannot use the Kaggle files.

The M5 files need a Kaggle login, so they are never committed. These numbers are random
draws around a weekly pattern, a yearly pattern and occasional promotions. They prove that
the pipeline runs, and say nothing about real demand.
"""
import numpy as np
import pandas as pd

ITEMS = {"SAMPLE_BREAD": 14.0, "SAMPLE_MILK": 22.0, "SAMPLE_SOAP": 5.0,
         "SAMPLE_BATTERIES": 2.5, "SAMPLE_SNACKS": 9.0}
STORES = {"CITY_1": 1.3, "CITY_2": 1.0, "COAST_1": 0.8, "HILLS_1": 0.6}
WEEKDAY_LIFT = np.array([0.9, 0.85, 0.85, 0.95, 1.1, 1.3, 1.2])  # Monday to Sunday


def make_sample(days: int = 730, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sales, calendar) shaped like sales_train_validation.csv and calendar.csv."""
    if days < 100:
        raise ValueError("At least 100 days are needed for features, training and evaluation")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    keys = [f"d_{i + 1}" for i in range(days)]
    weekly = WEEKDAY_LIFT[dates.dayofweek]
    rows = []
    for item, base in ITEMS.items():
        phase = rng.uniform(0, 2 * np.pi)
        yearly = 1 + 0.25 * np.sin(2 * np.pi * dates.dayofyear / 365.25 + phase)
        for store, size in STORES.items():
            promotion = np.ones(days)
            for start in rng.choice(days - 7, size=days // 60, replace=False):
                promotion[start:start + 7] = rng.uniform(1.4, 2.0)
            expected = base * size * weekly * yearly * promotion
            # Gamma-mixed Poisson, because shop sales vary more than plain Poisson counts.
            units = rng.poisson(expected * rng.gamma(shape=8, scale=1 / 8, size=days))
            rows.append({"item_id": item, "store_id": store, **dict(zip(keys, units.tolist()))})
    calendar = pd.DataFrame({"d": keys, "date": dates.strftime("%Y-%m-%d")})
    return pd.DataFrame(rows), calendar
