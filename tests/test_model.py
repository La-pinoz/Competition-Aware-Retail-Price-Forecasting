import numpy as np
import pytest
from sklearn.base import clone

from src.features import FEATURE_COLUMNS, TARGET_COLUMN, preprocess_training_data
from src.model import HurdlePriceModel


@pytest.fixture(scope="module")
def data(raw):
    df = preprocess_training_data(raw)
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]


@pytest.fixture(scope="module")
def fitted(data):
    X, y = data
    return HurdlePriceModel(n_estimators=30).fit(X, y)


def test_handles_missing_competitors(data):
    X, _ = data
    assert X.isna().any().any(), "masked competitor slots should reach the model as NaN"


def test_predictions_are_finite_and_shaped(fitted, data):
    X, _ = data
    pred = fitted.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()


def test_change_probability_is_a_probability(fitted, data):
    p = fitted.change_probability(data[0])
    assert ((p >= 0) & (p <= 1)).all()


def test_prediction_is_expected_log_ratio_in_dollars(fitted, data):
    X, _ = data
    expected = X["lag_unit_price"] * (np.exp(fitted.change_probability(X) * fitted.regressor_.predict(X)) - 1)
    np.testing.assert_allclose(fitted.predict(X), expected)


def test_recommended_price_stays_positive(fitted, data):
    X, _ = data
    assert (X["lag_unit_price"] + fitted.predict(X) > 0).all()


def test_is_a_scikit_learn_estimator(data):
    model = HurdlePriceModel(n_estimators=10, reg_min_samples_leaf=2)
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    X, y = data
    assert copy.fit(X, y).score(X, y) > 0  # in-sample sanity, not a quality claim


def test_is_deterministic(data):
    X, y = data
    a = HurdlePriceModel(n_estimators=20, random_state=7).fit(X, y).predict(X)
    b = HurdlePriceModel(n_estimators=20, random_state=7).fit(X, y).predict(X)
    np.testing.assert_allclose(a, b, rtol=1e-9)  # parallel tree averaging can differ in the last bits
