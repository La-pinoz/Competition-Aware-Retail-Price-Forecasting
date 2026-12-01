import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone

from src.evaluate import (
    Persistence,
    holdout_predictions,
    paired_bootstrap,
    regression_metrics,
    walk_forward_predictions,
)


class LatestTrainingMonth(BaseEstimator, RegressorMixin):
    """Predicts the latest month it was trained on, which exposes any look-ahead."""

    def fit(self, X, y):
        self.latest_ = X["month_number"].max()
        return self

    def predict(self, X):
        return np.full(len(X), self.latest_)


@pytest.fixture
def months() -> pd.DataFrame:
    """Two rows a month, Oct 2017 - Aug 2018. month_number counts from Jan 2017 = 0."""
    dates = pd.date_range("2017-10-01", "2018-08-01", freq="MS").repeat(2)
    return pd.DataFrame({
        "month_year": dates,
        "month_number": (dates.year - 2017) * 12 + dates.month - 1,
        "price_diff": np.arange(22.0),
        "lag_unit_price": np.arange(100.0, 122.0),
    })


def test_persistence_predicts_no_change_and_can_be_cloned():
    X = pd.DataFrame({"lag_unit_price": [10.0, 20.0, 30.0]})
    model = clone(Persistence()).fit(X, [5.0, -5.0, 1.0])
    np.testing.assert_array_equal(model.predict(X), [0.0, 0.0, 0.0])


def test_regression_metrics_on_a_worked_example():
    # errors are 2, 0, 0, -2; the true changes have total sum of squares 10
    metrics = regression_metrics(y_true=[3, -1, 0, 2], y_pred=[1, -1, 0, 4], lag_price=[10, 10, 10, 10])
    assert metrics == pytest.approx({
        "rmse": 2 ** 0.5,
        "mae": 1.0,
        "r2": 0.2,  # 1 - 8 / 10
        "pearson_final_price": 8 / 140 ** 0.5,  # final prices 13, 9, 10, 12 vs 11, 9, 10, 14
    })


def test_walk_forward_never_trains_on_the_month_it_predicts(months):
    model = LatestTrainingMonth()
    y, pred, lag = walk_forward_predictions(months, ["month_number"], model)
    # Jan-Jun 2018 are months 12-17: each is predicted having seen only up to the month before
    np.testing.assert_array_equal(pred, [11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16])
    np.testing.assert_array_equal(y, np.arange(6.0, 18.0))
    np.testing.assert_array_equal(lag, np.arange(106.0, 118.0))
    assert not hasattr(model, "latest_"), "the caller's model must be cloned, not fitted"


def test_holdout_trains_only_on_months_before_it(months):
    model = LatestTrainingMonth()
    y, pred, lag = holdout_predictions(months, ["month_number"], model)
    # Jul-Aug 2018 are predicted by one model that has seen up to June (month 17)
    np.testing.assert_array_equal(pred, [17, 17, 17, 17])
    np.testing.assert_array_equal(y, np.arange(18.0, 22.0))
    np.testing.assert_array_equal(lag, np.arange(118.0, 122.0))
    assert not hasattr(model, "latest_")


def test_paired_bootstrap_when_one_prediction_wins_every_row():
    y = np.zeros(6)
    closer, further = np.array([1.0, -1, 1, -1, 1, -1]), np.array([2.0, -3, 2, -3, 2, -3])
    assert paired_bootstrap(y, closer, further) == {"p_lower_mse": 1.0, "p_lower_mae": 1.0}
    assert paired_bootstrap(y, further, closer) == {"p_lower_mse": 0.0, "p_lower_mae": 0.0}


def test_paired_bootstrap_can_favour_a_model_on_mse_but_not_on_mae():
    # Every row: errors of 3 and 3 against errors of 0 and 5. Squares total 18 vs 25,
    # absolute values 6 vs 5, so a resample that mixes both row types evenly splits the two.
    y = np.zeros(2000)
    steady, spiky = np.full(2000, 3.0), np.tile([0.0, 5.0], 1000)
    assert paired_bootstrap(y, steady, spiky) == {"p_lower_mse": 1.0, "p_lower_mae": 0.0}
