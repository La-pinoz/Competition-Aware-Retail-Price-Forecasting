import numpy as np
import pandas as pd
import pytest

from src.features import COMPETITORS, DATE_FORMAT
from src.paths import ROOT


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "retail_price.csv")


@pytest.fixture(scope="session")
def reprice_last_month(raw):
    """The leakage-guard scenario: what if we had charged 37% more in the data's last month?

    The competitor slots that copy our row follow our price, as they would in the raw data,
    and that month's demand changes too. Only the last month is changed, so no later row
    lags on the new values.

    Returns a function: pipeline -> (frame as recorded, frame as repriced, last-month row mask).
    """
    month = pd.to_datetime(raw["month_year"], format=DATE_FORMAT)
    last = month == month.max()
    repriced = raw.copy()
    new_price = raw["unit_price"] * 1.37
    for i in COMPETITORS:
        # Repeats the rule in mask_own_listing_copies on purpose: a guard that called it
        # would share its bugs
        copied = last & np.isclose(raw[f"fp{i}"], raw["freight_price"], rtol=0, atol=1e-6)
        repriced.loc[copied, f"comp_{i}"] = new_price[copied]
    repriced.loc[last, "unit_price"] = new_price[last]
    repriced.loc[last, ["qty", "customers"]] *= 3

    def run(pipeline):
        before, after = pipeline(raw), pipeline(repriced)
        rows = before["month_year"] == month.max()
        assert rows.sum() > 0
        return before, after, rows

    return run


@pytest.fixture
def dashboard_input() -> dict:
    return {
        "selected_category": "watches_gifts",
        "product_weight_g": 950,
        "product_score": 4.1,
        "lag_unit_price": 89.90,
        "lag_freight_price": 17.50,
        "comp_1": 75.0, "fp1": 17.5,
        "comp_2": 89.9, "fp2": 17.5,
        "comp_3": 110.0, "fp3": 17.5,
        "lag_comp_1": 79.0, "lag_comp_2": 89.9, "lag_comp_3": 105.0,
        "prediction_date": "2018-08-01",
    }
