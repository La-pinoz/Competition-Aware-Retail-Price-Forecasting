import numpy as np
import pytest

from src.features import FEATURE_COLUMNS
from src.predict import load_prediction_model, make_prediction
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def bundle():
    return load_prediction_model(ROOT / "model.pkl")


def test_bundle_metadata(bundle):
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert {"model", "shap_background", "months_since_start_range", "lag_unit_price_range"} <= bundle.keys()


def test_prediction_adds_up(bundle, dashboard_input):
    price, change, explanation, row, notes, p_change = make_prediction(bundle, dashboard_input)
    assert price == pytest.approx(dashboard_input["lag_unit_price"] + change)
    assert 0 <= p_change <= 1
    assert notes == []
    # SHAP contributions plus the base value reproduce the prediction exactly
    assert explanation.base_values + explanation.values.sum() == pytest.approx(change, abs=1e-6)
    assert list(row.columns) == FEATURE_COLUMNS


def test_matching_competitors_means_little_change(bundle, dashboard_input):
    price = dashboard_input["lag_unit_price"]
    same = {**dashboard_input, **{f"comp_{i}": price for i in (1, 2, 3)},
            **{f"lag_comp_{i}": price for i in (1, 2, 3)}}
    _, change, *_ = make_prediction(bundle, same)
    assert abs(change) < 0.05 * dashboard_input["lag_unit_price"]


def test_out_of_range_inputs_are_flagged(bundle, dashboard_input):
    odd = {**dashboard_input, "prediction_date": "2021-01-01", "lag_unit_price": 5000.0}
    *_, notes, _ = make_prediction(bundle, odd)
    assert len(notes) == 2
    assert np.isfinite(make_prediction(bundle, odd)[1])
