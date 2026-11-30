"""Model / preprocessing / target experiments for the price-change model.

Selection protocol (to avoid tuning on the small holdout):
  * Walk-forward validation: for each month Jan–Jun 2018, train on every earlier
    month and predict that month. Pooled predictions (~260 rows) are scored.
  * The Jul–Aug 2018 holdout is scored too, but only to *confirm* a choice made
    on walk-forward results, never to make it.

Run from the project root:
    python -m experiments.run_experiments            # all stages
    python -m experiments.run_experiments --stage features
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import mask_own_listing_copies

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATE_FORMAT = "%d-%m-%Y"
WF_MONTHS = pd.date_range("2018-01-01", "2018-06-01", freq="MS")
HOLDOUT_START = pd.Timestamp("2018-07-01")
CATS = ["computers_accessories", "consoles_games", "cool_stuff", "furniture_decor",
        "garden_tools", "health_beauty", "perfumery", "watches_gifts"]

# --------------------------------------------------------------------------
# Feature frame: every column here is knowable before the month is priced
# --------------------------------------------------------------------------


def build_frame(raw: pd.DataFrame, consecutive_only: bool = True, mask_copies: bool = True) -> pd.DataFrame:
    # mask_copies=False reproduces the leaky setup (competitor slots that copy our own row)
    df = mask_own_listing_copies(raw) if mask_copies else raw.copy()
    df["month_year"] = pd.to_datetime(df["month_year"], format=DATE_FORMAT)
    df = df.sort_values(["product_id", "month_year"]).reset_index(drop=True)
    g = df.groupby("product_id")

    prev_date = g["month_year"].shift(1)
    df["months_since_last"] = ((df["month_year"].dt.year - prev_date.dt.year) * 12
                               + df["month_year"].dt.month - prev_date.dt.month)
    for col in ["unit_price", "freight_price", "qty", "customers", "comp_1", "comp_2", "comp_3"]:
        df[f"lag_{col}"] = g[col].shift(1)
    df["lag2_unit_price"] = g["unit_price"].shift(2)

    lag = df["lag_unit_price"]
    comps = df[["comp_1", "comp_2", "comp_3"]]
    for i in (1, 2, 3):
        df[f"comp{i}_gap"] = lag - df[f"comp_{i}"]
        df[f"fp{i}_gap"] = df["lag_freight_price"] - df[f"fp{i}"]
        df[f"comp{i}_logratio"] = np.log(lag / df[f"comp_{i}"])
        df[f"comp{i}_moved"] = np.log(df[f"comp_{i}"] / df[f"lag_comp_{i}"])  # competitor's own change
        df[f"ps{i}_gap"] = df["product_score"] - df[f"ps{i}"]
    df["comp_min_logratio"] = np.log(lag / comps.min(axis=1))
    df["comp_mean_logratio"] = np.log(lag / comps.mean(axis=1))
    df["comp_min_gap"] = lag - comps.min(axis=1)
    df["prev_change_pct"] = lag / df["lag2_unit_price"] - 1
    df["prev_changed"] = (df["prev_change_pct"].abs() > 1e-9).astype(float)
    # mean reversion: last price vs the product's own history up to last month
    df["hist_mean_price"] = g["unit_price"].transform(lambda s: s.shift(1).expanding().mean())
    df["lag_vs_hist"] = np.log(lag / df["hist_mean_price"])
    df["lag_log_qty"] = np.log1p(df["lag_qty"])

    m, y = df["month_year"].dt.month, df["month_year"].dt.year
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    df["months_since_start"] = (y - 2017) * 12 + (m - 1)
    for c in CATS:
        df[f"cat_{c}"] = (df["product_category_name"] == c).astype(int)

    df = df.dropna(subset=["lag_unit_price", "lag_freight_price"])
    if consecutive_only:
        df = df[df["months_since_last"] == 1]
    df["price_diff"] = df["unit_price"] - df["lag_unit_price"]
    return df.sort_values(["month_year", "product_id"]).reset_index(drop=True)


CAT_COLS = [f"cat_{c}" for c in CATS]
TIME = ["month_sin", "month_cos", "months_since_start"]
BASE = (["product_weight_g", "product_score", "lag_unit_price"]
        + [f"comp{i}_gap" for i in (1, 2, 3)] + [f"fp{i}_gap" for i in (1, 2, 3)] + TIME + CAT_COLS)
RATIO = (["product_weight_g", "product_score", "lag_unit_price"]
         + [f"comp{i}_logratio" for i in (1, 2, 3)] + ["comp_min_logratio", "comp_mean_logratio"]
         + [f"fp{i}_gap" for i in (1, 2, 3)] + TIME + CAT_COLS)
MOVES = [f"comp{i}_moved" for i in (1, 2, 3)]
HISTORY = ["prev_change_pct", "prev_changed", "lag_vs_hist"]
DEMAND = ["lag_log_qty", "lag_customers"]
CALENDAR = ["weekday", "weekend", "holiday"]
PRODUCT = ["product_name_lenght", "product_description_lenght", "product_photos_qty", "volume"]
SCORES = [f"ps{i}_gap" for i in (1, 2, 3)]

FEATURE_SETS = {
    "base (current)": BASE,
    "base - cats/time": [c for c in BASE if c not in CAT_COLS + TIME],
    "ratio": RATIO,
    "base+ratio": BASE + RATIO[3:8],
    "ratio+moves": RATIO + MOVES,
    "ratio+history": RATIO + HISTORY,
    "ratio+demand": RATIO + DEMAND,
    "ratio+calendar": RATIO + CALENDAR,
    "ratio+product": RATIO + PRODUCT,
    "ratio+scores": RATIO + SCORES,
    "ratio+all": RATIO + MOVES + HISTORY + DEMAND + CALENDAR + PRODUCT + SCORES,
    "compact": ["lag_unit_price", "comp_min_logratio", "comp_mean_logratio",
                "comp1_logratio", "comp2_logratio", "comp3_logratio", "lag_vs_hist",
                "cat_watches_gifts"],
}

# --------------------------------------------------------------------------
# Targets: model a transformed target, always score on the price_diff scale
# --------------------------------------------------------------------------
TARGETS = {
    "diff": (lambda d: d["price_diff"], lambda p, d: p),
    "pct": (lambda d: d["price_diff"] / d["lag_unit_price"], lambda p, d: p * d["lag_unit_price"]),
    "logratio": (lambda d: np.log(d["unit_price"] / d["lag_unit_price"]),
                 lambda p, d: d["lag_unit_price"] * (np.exp(p) - 1)),
}

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


class Persistence(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class Hurdle(BaseEstimator, RegressorMixin):
    """P(price changes) from a classifier x size of change from a regressor trained on changes.

    mode="expected": p * size (MSE-optimal); mode="gate": size if p > threshold else 0 (MAE-friendly).
    """

    def __init__(self, regressor=None, mode="expected", threshold=0.5, eps=1e-6):
        self.regressor, self.mode, self.threshold, self.eps = regressor, mode, threshold, eps

    def fit(self, X, y):
        changed = np.abs(np.asarray(y)) > self.eps
        self.clf_ = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0,
                                           n_jobs=-1).fit(X, changed)
        self.reg_ = clone(self.regressor).fit(X[changed], np.asarray(y)[changed])
        return self

    def predict(self, X):
        p = self.clf_.predict_proba(X)[:, list(self.clf_.classes_).index(True)]
        size = self.reg_.predict(X)
        return p * size if self.mode == "expected" else np.where(p > self.threshold, size, 0.0)


class Shrunk(BaseEstimator, RegressorMixin):
    """Scales predictions toward zero (the strong 'no change' prior)."""

    def __init__(self, base=None, alpha=0.5):
        self.base, self.alpha = base, alpha

    def fit(self, X, y):
        self.base_ = clone(self.base).fit(X, y)
        return self

    def predict(self, X):
        return self.alpha * self.base_.predict(X)


def impute(model):
    """For models without native NaN support (blanked competitor slots)."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), model)


def rf(**kw):
    params = {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 4} | kw
    return RandomForestRegressor(random_state=42, n_jobs=-1, **params)


MODELS = {
    "persistence": lambda: Persistence(),
    "linear": lambda: impute(make_pipeline(StandardScaler(), LinearRegression())),
    "ridge": lambda: impute(make_pipeline(StandardScaler(), Ridge(alpha=10))),
    "huber": lambda: impute(make_pipeline(StandardScaler(),
                                          HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000))),
    "rf (current)": lambda: rf(),
    "rf leaf8": lambda: rf(min_samples_leaf=8, max_features=0.5),
    "rf abs-loss": lambda: rf(criterion="absolute_error", n_estimators=150),
    "extra trees": lambda: ExtraTreesRegressor(n_estimators=400, min_samples_leaf=4, max_features=0.7,
                                               random_state=42, n_jobs=-1),
    "gbr huber": lambda: impute(GradientBoostingRegressor(loss="huber", n_estimators=300, learning_rate=0.03,
                                                          max_depth=3, subsample=0.8, random_state=42)),
    "gbr abs": lambda: impute(GradientBoostingRegressor(loss="absolute_error", n_estimators=300,
                                                        learning_rate=0.03, max_depth=3, subsample=0.8,
                                                        random_state=42)),
    "histgb": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_depth=4,
                                                    min_samples_leaf=10, l2_regularization=1.0,
                                                    random_state=42),
    "hurdle rf expected": lambda: Hurdle(rf(min_samples_leaf=3), "expected"),
    "hurdle rf gate": lambda: Hurdle(rf(min_samples_leaf=3), "gate"),
    "rf shrink 0.5": lambda: Shrunk(rf(), 0.5),
}

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    big = np.abs(y) >= 5
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
        # did we call the direction of real moves (|change| >= $5)?
        "dir_acc_big": float(np.mean(np.sign(p[big]) == np.sign(y[big]))) if big.any() else np.nan,
    }


def evaluate(df, features, model_factory, target="diff", clip=None):
    to_t, from_t = TARGETS[target]

    def fit_predict(train, test):
        yt = to_t(train)
        if clip is not None:  # winsorize extreme moves in the training target only
            lo, hi = yt.quantile([clip, 1 - clip])
            yt = yt.clip(lo, hi)
        model = model_factory().fit(train[features], yt)
        return from_t(model.predict(test[features]), test)

    wf_y, wf_p = [], []
    for month in WF_MONTHS:
        train, test = df[df["month_year"] < month], df[df["month_year"] == month]
        wf_y.append(test["price_diff"].values)
        wf_p.append(np.asarray(fit_predict(train, test)))
    train, test = df[df["month_year"] < HOLDOUT_START], df[df["month_year"] >= HOLDOUT_START]
    ho = score(test["price_diff"], fit_predict(train, test))
    wf = score(np.concatenate(wf_y), np.concatenate(wf_p))
    return {"wf_rmse": wf["rmse"], "wf_mae": wf["mae"], "wf_dir": wf["dir_acc_big"],
            "ho_rmse": ho["rmse"], "ho_mae": ho["mae"], "ho_dir": ho["dir_acc_big"]}


def run(rows, name):
    out = pd.DataFrame(rows).round(3)
    print(f"\n=== {name} ===")
    print(out.sort_values("wf_rmse").to_string(index=False))
    return out.assign(stage=name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all")
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "retail_price.csv")
    df = build_frame(raw)
    print(f"rows {len(df)} | walk-forward rows {df['month_year'].isin(WF_MONTHS).sum()} "
          f"| holdout rows {(df['month_year'] >= HOLDOUT_START).sum()}")
    results = []
    stages = args.stage.split(",")

    if args.stage == "all" or "features" in stages:
        rows = [{"features": k, "model": "rf (current)", **evaluate(df, v, MODELS["rf (current)"])}
                for k, v in FEATURE_SETS.items()]
        rows.append({"features": "persistence", "model": "-", **evaluate(df, BASE, MODELS["persistence"])})
        # keep rows after a gap, with months_since_last as a feature
        df_all = build_frame(raw, consecutive_only=False)
        rows.append({"features": "base + keep gap rows", "model": "rf (current)",
                     **evaluate(df_all, BASE + ["months_since_last"], MODELS["rf (current)"])})
        # for reference only: the same features without blanking own-listing copies (leaky)
        df_leaky = build_frame(raw, mask_copies=False)
        rows.append({"features": "ratio, LEAKY (copies not masked)", "model": "rf (current)",
                     **evaluate(df_leaky, RATIO, MODELS["rf (current)"])})
        results.append(run(rows, "features (model = current RF)"))

    if args.stage == "all" or "models" in stages:
        rows = []
        for fs in ["base (current)", "ratio"]:
            for name, factory in MODELS.items():
                rows.append({"features": fs, "model": name,
                             **evaluate(df, FEATURE_SETS[fs], factory)})
        results.append(run(rows, "models"))

    if args.stage == "all" or "targets" in stages:
        rows = []
        for fs in ["base (current)", "ratio"]:
            for model in ["rf (current)", "extra trees", "gbr huber", "hurdle rf expected"]:
                for target in TARGETS:
                    for clip in (None, 0.02):
                        rows.append({"features": fs, "model": model, "target": target, "clip": clip,
                                     **evaluate(df, FEATURE_SETS[fs], MODELS[model], target, clip)})
        results.append(run(rows, "targets / winsorizing"))

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"experiments_{args.stage.replace(',', '_')}.csv"
    pd.concat(results).to_csv(path, index=False)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
