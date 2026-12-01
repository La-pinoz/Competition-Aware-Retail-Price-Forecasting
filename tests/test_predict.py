from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS
from src.paths import ROOT
from src.predict import input_warnings, load_prediction_model, make_prediction


@pytest.fixture(scope="module")
def bundle():
    return load_prediction_model(ROOT / "model.pkl")


def test_bundle_metadata(bundle):
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert {"model", "shap_background", "months_since_start_range", "lag_unit_price_range"} <= bundle.keys()


def test_prediction_adds_up(bundle, dashboard_input):
    result = make_prediction(bundle, dashboard_input)
    assert result.recommended_price == pytest.approx(
        dashboard_input["lag_unit_price"] + result.price_change)
    assert 0 <= result.change_probability <= 1
    assert result.warnings == []
    # SHAP contributions plus the base value reproduce the prediction exactly
    explanation = result.explanation
    assert explanation.base_values + explanation.values.sum() == pytest.approx(result.price_change, abs=1e-6)
    assert list(result.features.columns) == FEATURE_COLUMNS


def test_explanation_is_repeatable(bundle, dashboard_input):
    """Two identical clicks must draw identical SHAP bars."""
    first, second = (make_prediction(bundle, dashboard_input).explanation for _ in range(2))
    # atol: parallel tree averaging can differ in the last bits
    np.testing.assert_allclose(first.values, second.values, rtol=0, atol=1e-9)


def test_explanation_is_repeatable_when_dashboard_sessions_overlap(bundle, dashboard_input):
    """Streamlit runs each session on its own thread, and SHAP draws from NumPy's shared generator."""
    def bars(_):
        return make_prediction(bundle, dashboard_input).explanation.values

    alone = bars(0)
    with ThreadPoolExecutor(max_workers=4) as sessions:
        for together in sessions.map(bars, range(4)):
            np.testing.assert_allclose(together, alone, rtol=0, atol=1e-9)


def test_matching_competitors_means_little_change(bundle, dashboard_input):
    price = dashboard_input["lag_unit_price"]
    same = {**dashboard_input, **{f"comp_{i}": price for i in (1, 2, 3)},
            **{f"lag_comp_{i}": price for i in (1, 2, 3)}}
    assert abs(make_prediction(bundle, same).price_change) < 0.05 * price


def test_out_of_range_inputs_are_flagged(bundle, dashboard_input):
    odd = {**dashboard_input, "prediction_date": "2021-01-01", "lag_unit_price": 5000.0}
    result = make_prediction(bundle, odd)
    assert len(result.warnings) == 2
    assert np.isfinite(result.price_change)


def test_month_warning_names_the_training_period_stored_in_the_bundle():
    # months are counted from Jan 2017 = 0, so 2 is Mar 2017 and 14 is Mar 2018
    bundle = {"months_since_start_range": [2, 14], "lag_unit_price_range": [1.0, 100.0]}
    row = pd.DataFrame({"months_since_start": [15], "lag_unit_price": [50.0]})
    [note] = input_warnings(bundle, row)
    assert "(Mar 2017 – Mar 2018)" in note
