"""Evaluation code shared by src/train.py, src/report.py and experiments/."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import TARGET_COLUMN

HOLDOUT_START = pd.Timestamp("2018-07-01")
WALK_FORWARD_MONTHS = pd.date_range("2018-01-01", "2018-06-01", freq="MS")
SEEDS = range(5)  # for seed-stability checks


class Persistence(BaseEstimator, RegressorMixin):
    """'Keep last month's price' baseline: predicts a price change of zero."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def single_rf(random_state: int = 42) -> RandomForestRegressor:
    """The single random forest that the hurdle model is compared against."""
    return RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_leaf=4, min_samples_split=10,
        random_state=random_state, n_jobs=-1)


def regression_metrics(y_true, y_pred, lag_price) -> dict:
    """Scores predicted price changes (in dollars).

    ``pearson_final_price`` correlates actual with predicted *final* price. It is
    about 0.99 even for Persistence, which shows it is not evidence of skill.
    """
    y_true, y_pred, lag_price = map(np.asarray, (y_true, y_pred, lag_price))
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_final_price": float(pearsonr(lag_price + y_true, lag_price + y_pred)[0]),
    }


def _fit_predict(model, train, test, features):
    """Fits a fresh copy of ``model`` on ``train``; returns (actual, predicted, lag price) on ``test``."""
    fitted = clone(model).fit(train[features], train[TARGET_COLUMN])
    return (test[TARGET_COLUMN].to_numpy(), fitted.predict(test[features]),
            test["lag_unit_price"].to_numpy())


def walk_forward_predictions(df: pd.DataFrame, features: list[str], model):
    """Predicts each walk-forward month from all earlier months.

    Returns (y, pred, lag_price), pooled over the months.
    """
    steps = [_fit_predict(model, df[df["month_year"] < month], df[df["month_year"] == month], features)
             for month in WALK_FORWARD_MONTHS]
    y, pred, lag = (np.concatenate(parts) for parts in zip(*steps, strict=True))
    return y, pred, lag


def holdout_predictions(df: pd.DataFrame, features: list[str], model):
    """Predicts every month from HOLDOUT_START on with one model trained on the months before.

    Returns (y, pred, lag_price).
    """
    return _fit_predict(model, df[df["month_year"] < HOLDOUT_START],
                        df[df["month_year"] >= HOLDOUT_START], features)


def paired_bootstrap(y, pred, reference_pred, n_resamples: int = 5000, seed: int = 0) -> dict:
    """How often ``pred`` beats ``reference_pred`` when the same rows are resampled for both.

    Rows are drawn with replacement. Returns the share of resamples in which
    ``pred`` has the strictly lower squared error, and absolute error.
    """
    y, pred, reference_pred = map(np.asarray, (y, pred, reference_pred))
    rows = np.random.default_rng(seed).integers(0, len(y), size=(n_resamples, len(y)))
    squared_gain = (y - pred) ** 2 - (y - reference_pred) ** 2
    absolute_gain = np.abs(y - pred) - np.abs(y - reference_pred)
    return {
        "p_lower_mse": float((squared_gain[rows].mean(axis=1) < 0).mean()),
        "p_lower_mae": float((absolute_gain[rows].mean(axis=1) < 0).mean()),
    }
