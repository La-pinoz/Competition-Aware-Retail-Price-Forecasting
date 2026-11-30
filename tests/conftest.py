from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "retail_price.csv")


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
