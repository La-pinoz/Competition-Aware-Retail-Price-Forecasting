import numpy as np
import pandas as pd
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


def test_size_regressor_learns_from_changed_months_only(data):
    """Months without a price change must not affect it, not even through its clipping limits."""
    X, y = data
    changed = y.abs() > 1e-6
    assert 0 < changed.sum() < len(y)
    changed_only = HurdlePriceModel(n_estimators=20).fit(X[changed], y[changed])
    # The same changed months, in the same order, followed by every unchanged one
    both = HurdlePriceModel(n_estimators=20).fit(pd.concat([X[changed], X[~changed]]),
                                                 pd.concat([y[changed], y[~changed]]))
    np.testing.assert_allclose(both.regressor_.predict(X), changed_only.regressor_.predict(X))


def test_extreme_training_moves_are_clipped(data):
    """A 20% clip keeps the regressor's output inside the middle 60% of the moves it trained on."""
    X, y = data
    changed = y.abs() > 1e-6
    moves = np.log((X["lag_unit_price"] + y) / X["lag_unit_price"])[changed]
    model = HurdlePriceModel(n_estimators=20, clip_quantile=0.2, reg_min_samples_leaf=1).fit(X, y)
    sizes = model.regressor_.predict(X)
    assert sizes.min() >= np.quantile(moves, 0.2) - 1e-9
    assert sizes.max() <= np.quantile(moves, 0.8) + 1e-9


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
