"""The price-change model.

A hurdle model, chosen in experiments/ because most product-months have no
price change at all (~52% exactly zero):

    predicted log(new / old price) = P(price changes) x E[log ratio | it changes]

* A random-forest classifier estimates P(change).
* A random-forest regressor, trained only on months where the price changed,
  estimates the size of the change as a log ratio (scale-free across cheap and
  expensive products). Extreme training moves are clipped at the 2%/98% quantiles
  of those changed months. Unchanged months (log ratio exactly 0) are left out of
  the quantiles too: counted in, they would pull both limits towards zero.
* The result is converted back to dollars: lag_unit_price x (exp(prediction) - 1).

The estimator takes features (which must include ``lag_unit_price``) and the
dollar price change as ``y``, so it plugs into scikit-learn tools as-is.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

CLIP_QUANTILE = 0.02
CHANGE_EPS = 1e-6  # a smaller dollar move counts as "price unchanged"


def to_log_ratio(change, lag_price):
    """Dollar price change -> log(new price / old price)."""
    return np.log((lag_price + change) / lag_price)


def from_log_ratio(log_ratio, lag_price):
    """log(new price / old price) -> dollar price change."""
    return lag_price * (np.exp(log_ratio) - 1)


def clip_extremes(values, quantile):
    """Pulls values beyond the quantile and (1 - quantile) points back to those limits."""
    low, high = np.quantile(values, [quantile, 1 - quantile])
    return np.clip(values, low, high)


class HurdlePriceModel(BaseEstimator, RegressorMixin):
    def __init__(self, clf_min_samples_leaf=3, reg_min_samples_leaf=4, reg_max_depth=15,
                 n_estimators=300, clip_quantile=CLIP_QUANTILE, change_eps=CHANGE_EPS, random_state=42):
        self.clf_min_samples_leaf = clf_min_samples_leaf
        self.reg_min_samples_leaf = reg_min_samples_leaf
        self.reg_max_depth = reg_max_depth
        self.n_estimators = n_estimators
        self.clip_quantile = clip_quantile
        self.change_eps = change_eps
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y):
        lag = X["lag_unit_price"].to_numpy(dtype=float)
        y = np.asarray(y, dtype=float)
        changed = np.abs(y) > self.change_eps
        sizes = to_log_ratio(y[changed], lag[changed])
        if self.clip_quantile:
            sizes = clip_extremes(sizes, self.clip_quantile)

        self.classifier_ = RandomForestClassifier(
            n_estimators=self.n_estimators, min_samples_leaf=self.clf_min_samples_leaf,
            random_state=self.random_state, n_jobs=-1).fit(X, changed)
        self.regressor_ = RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.reg_max_depth,
            min_samples_leaf=self.reg_min_samples_leaf,
            random_state=self.random_state, n_jobs=-1).fit(X[changed], sizes)
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def change_probability(self, X) -> np.ndarray:
        classes = list(self.classifier_.classes_)
        if True not in classes:  # degenerate training data: never changed
            return np.zeros(len(X))
        return self.classifier_.predict_proba(X)[:, classes.index(True)]

    def predict_log_ratio(self, X) -> np.ndarray:
        return self.change_probability(X) * self.regressor_.predict(X)

    def predict(self, X) -> np.ndarray:
        """Predicted price change in dollars."""
        lag = X["lag_unit_price"].to_numpy(dtype=float)
        return from_log_ratio(self.predict_log_ratio(X), lag)
