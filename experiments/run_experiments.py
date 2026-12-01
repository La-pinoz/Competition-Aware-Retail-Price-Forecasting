"""Feature, model and target experiments for the price-change model.

Run from the project root (writes reports/experiments_all.csv):
    python -m experiments.run_experiments

Selection protocol (to avoid tuning on the small holdout):
  * Features, target and model family are chosen on walk-forward scores: each
    month of Jan–Jun 2018 is predicted by a model trained on all earlier months.
  * The Jul–Aug 2018 holdout is scored too, but only to confirm a choice,
    never to make it.
  * The deployed leaf sizes are not taken from here: src/train.py picks them
    with its own cross-validated grid search.

Stages:
  1. feature sets, all with the same single random forest on the dollar change
  2. model families on the deployed features, all with the hurdle model's target
     (log ratio, extreme moves clipped), so that only the model differs
  3. target transform x clipping
  4. hurdle model grid; the setting with the lowest walk-forward RMSE is the "winner"
  5. paired bootstrap of the winner against reference models
  6. seed stability of the winner
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import (
    HOLDOUT_START,
    WALK_FORWARD_MONTHS,
    Persistence,
    holdout_predictions,
    paired_bootstrap,
    regression_metrics,
    single_rf,
    walk_forward_predictions,
)
from src.features import CAT_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN, build_candidate_features
from src.model import CLIP_QUANTILE, HurdlePriceModel, clip_extremes, from_log_ratio, to_log_ratio
from src.train import PARAM_GRID

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(5)

# scikit-learn 1.9.1 sometimes raises this from inside its own parallel forests, hundreds of
# times per run. The results are the same with or without it. All other warnings still show.
warnings.filterwarnings("ignore", message=r"`sklearn\.utils\.parallel\.delayed` should be used",
                        category=UserWarning)

# Feature sets, built from named groups of columns
PRODUCT_AND_PRICE = ["product_weight_g", "product_score", "lag_unit_price"]
FREIGHT_TIME_CATEGORY = ["fp1_gap", "fp2_gap", "fp3_gap",
                         "month_sin", "month_cos", "months_since_start", *CAT_COLUMNS]

DOLLAR_GAPS = ["comp1_gap", "comp2_gap", "comp3_gap"]
LOG_RATIOS = ["comp1_logratio", "comp2_logratio", "comp3_logratio"]
MIN_MEAN_RATIOS = ["comp_min_logratio", "comp_mean_logratio"]
COMPETITOR_MOVES = ["comp1_moved", "comp2_moved", "comp3_moved"]

PRICE_HISTORY = ["prev_change_pct", "prev_changed", "lag_vs_hist"]
DEMAND = ["lag_log_qty", "lag_customers"]
CALENDAR = ["weekday", "weekend", "holiday"]
LISTING = ["product_name_lenght", "product_description_lenght", "product_photos_qty", "volume"]
REVIEW_SCORES = ["ps1_gap", "ps2_gap", "ps3_gap"]

RATIO_SET = PRODUCT_AND_PRICE + LOG_RATIOS + MIN_MEAN_RATIOS + FREIGHT_TIME_CATEGORY

FEATURE_SETS = {
    "dollar gaps": PRODUCT_AND_PRICE + DOLLAR_GAPS + FREIGHT_TIME_CATEGORY,
    "log ratios, no min/mean": PRODUCT_AND_PRICE + LOG_RATIOS + FREIGHT_TIME_CATEGORY,
    "log ratios": RATIO_SET,
    "log ratios + moves (deployed)": FEATURE_COLUMNS,
    "log ratios + price history": RATIO_SET + PRICE_HISTORY,
    "log ratios + demand": RATIO_SET + DEMAND,
    "log ratios + calendar": RATIO_SET + CALENDAR,
    "log ratios + listing": RATIO_SET + LISTING,
    "log ratios + review scores": RATIO_SET + REVIEW_SCORES,
    "log ratios + all of the above": (RATIO_SET + COMPETITOR_MOVES + PRICE_HISTORY + DEMAND
                                      + CALENDAR + LISTING + REVIEW_SCORES),
}

# Targets: name -> (dollar change to what the model learns, model output back to dollars)
TARGETS = {
    "dollar change": (lambda change, lag: change,
                      lambda output, lag: output),
    "% change": (lambda change, lag: change / lag,
                 lambda output, lag: output * lag),
    "log ratio": (to_log_ratio, from_log_ratio),
}


class TransformedTarget(BaseEstimator, RegressorMixin):
    """Trains ``model`` on a transformed price change and predicts in dollars.

    clip_quantile clips extreme values of the transformed training target.
    """

    def __init__(self, model, target="log ratio", clip_quantile=CLIP_QUANTILE):
        self.model = model
        self.target = target
        self.clip_quantile = clip_quantile

    def fit(self, X, y):
        to_target, _ = TARGETS[self.target]
        values = to_target(np.asarray(y, dtype=float), X["lag_unit_price"].to_numpy(float))
        if self.clip_quantile:
            values = clip_extremes(values, self.clip_quantile)
        self.model_ = clone(self.model).fit(X, values)
        return self

    def predict(self, X):
        _, to_dollars = TARGETS[self.target]
        return to_dollars(self.model_.predict(X), X["lag_unit_price"].to_numpy(float))


def impute(model):
    """For models that can't take NaN (the blanked competitor slots)."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), model)


def forest(**params):
    return RandomForestRegressor(max_depth=15, random_state=42, n_jobs=-1, **params)


def extra_trees(min_samples_leaf=4):
    return ExtraTreesRegressor(n_estimators=400, min_samples_leaf=min_samples_leaf, max_features=0.7,
                               random_state=42, n_jobs=-1)


def boosting(loss):
    return impute(GradientBoostingRegressor(loss=loss, n_estimators=300, learning_rate=0.03,
                                            max_depth=3, subsample=0.8, random_state=42))


MODEL_FAMILIES = {
    "linear regression": impute(make_pipeline(StandardScaler(), LinearRegression())),
    "ridge": impute(make_pipeline(StandardScaler(), Ridge(alpha=10))),
    "Huber regression": impute(make_pipeline(
        StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000))),
    "random forest": single_rf(),
    "random forest, bigger leaves": forest(n_estimators=300, min_samples_leaf=8, max_features=0.5),
    "random forest, MAE loss": forest(n_estimators=150, min_samples_leaf=4, criterion="absolute_error"),
    "extra trees": extra_trees(),
    "extra trees, bigger leaves": extra_trees(min_samples_leaf=8),
    "gradient boosting, Huber loss": boosting("huber"),
    "gradient boosting, MAE loss": boosting("absolute_error"),
    "hist gradient boosting": HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.03, max_depth=4, min_samples_leaf=10, l2_regularization=1.0,
        random_state=42),
}
MODELS_FOR_TARGET_STAGE = ["random forest", "extra trees", "gradient boosting, Huber loss"]

# The stages. Each one produces a list of result rows.


def score(df, features, model) -> dict:
    """Walk-forward errors (used to choose) and holdout errors (used to confirm).

    Only months that follow the previous calendar month are scored, so a setup
    that also trains on gap rows is compared on the same test rows as the rest.
    """
    splits = (("wf", walk_forward_predictions, df["month_year"].isin(WALK_FORWARD_MONTHS)),
              ("ho", holdout_predictions, df["month_year"] >= HOLDOUT_START))
    errors = {}
    for prefix, predict, test_rows in splits:
        y, pred, lag = predict(df, features, model)
        # The row filter below is only valid if predictions come back in the frame's row order
        assert np.array_equal(y, df.loc[test_rows, TARGET_COLUMN]), "frame must be sorted by month"
        scored = (df.loc[test_rows, "months_since_last"] == 1).to_numpy()
        metrics = regression_metrics(y[scored], pred[scored], lag[scored])
        errors |= {f"{prefix}_rmse": metrics["rmse"], f"{prefix}_mae": metrics["mae"]}
    return errors


def feature_set_stage(raw, df) -> list[dict]:
    def row(label, frame, features):
        return {"features": label, "model": "random forest", "target": "dollar change",
                **score(frame, features, single_rf())}

    rows = [row(label, df, features) for label, features in FEATURE_SETS.items()]

    # Also train on months that follow a gap, telling the model how long the gap was
    with_gaps = build_candidate_features(raw, consecutive_only=False)
    rows.append(row("deployed + gap rows and gap length", with_gaps,
                    FEATURE_COLUMNS + ["months_since_last"]))

    # For reference only: without blanking own-listing copies, the features leak this month's price
    leaky = build_candidate_features(raw, mask_copies=False)
    rows.append(row("log ratios, LEAKY (copies not masked)", leaky, RATIO_SET))

    rows.append({"features": "-", "model": "persistence", **score(df, FEATURE_COLUMNS, Persistence())})
    return rows


def model_family_stage(df) -> list[dict]:
    rows = [{"model": name, "target": "log ratio", "clip": CLIP_QUANTILE,
             **score(df, FEATURE_COLUMNS, TransformedTarget(model))}
            for name, model in MODEL_FAMILIES.items()]
    # The hurdle model transforms and clips the target itself
    rows.append({"model": "hurdle model", "target": "log ratio", "clip": CLIP_QUANTILE,
                 **score(df, FEATURE_COLUMNS, HurdlePriceModel(clip_quantile=CLIP_QUANTILE))})
    rows.append({"model": "persistence", **score(df, FEATURE_COLUMNS, Persistence())})
    return rows


def target_stage(df) -> list[dict]:
    # The hurdle model is built around the log ratio; its clipping is compared in the next stage
    return [{"model": name, "target": target, "clip": clip,
             **score(df, FEATURE_COLUMNS, TransformedTarget(MODEL_FAMILIES[name], target, clip))}
            for name in MODELS_FOR_TARGET_STAGE
            for target in TARGETS
            for clip in (None, CLIP_QUANTILE)]


def hurdle_labels(params: dict) -> dict:
    """The result columns that identify one hurdle setting."""
    leaf_sizes = {name: value for name, value in params.items() if name != "clip_quantile"}
    return {"model": "hurdle model", "target": "log ratio", "clip": params["clip_quantile"], **leaf_sizes}


def hurdle_grid_stage(df) -> tuple[list[dict], dict]:
    """Returns the result rows and the parameters with the lowest walk-forward RMSE."""
    grid = list(ParameterGrid({**PARAM_GRID, "clip_quantile": [None, CLIP_QUANTILE]}))
    rows = [{**hurdle_labels(params), **score(df, FEATURE_COLUMNS, HurdlePriceModel(**params))}
            for params in grid]
    best = min(range(len(grid)), key=lambda i: rows[i]["wf_rmse"])
    return rows, grid[best]


def bootstrap_stage(df, winner: dict) -> list[dict]:
    y, pred, _ = walk_forward_predictions(df, FEATURE_COLUMNS, HurdlePriceModel(**winner))
    references = {
        "persistence": (FEATURE_COLUMNS, Persistence()),
        "random forest": (FEATURE_COLUMNS, single_rf()),
        "winner without competitor moves": (RATIO_SET, HurdlePriceModel(**winner)),
    }
    rows = []
    for name, (features, model) in references.items():
        _, reference_pred, _ = walk_forward_predictions(df, features, model)
        rows.append({**hurdle_labels(winner), "compared_with": name,
                     **paired_bootstrap(y, pred, reference_pred)})
    return rows


def seed_stage(df, winner: dict) -> list[dict]:
    rows = [{**hurdle_labels(winner), "seed": seed,
             **score(df, FEATURE_COLUMNS, HurdlePriceModel(**winner, random_state=seed))}
            for seed in SEEDS]
    errors = pd.DataFrame(rows)[["wf_rmse", "wf_mae", "ho_rmse", "ho_mae"]]
    rows.append({**hurdle_labels(winner), "seed": "mean", **errors.mean().to_dict()})
    # population standard deviation over the seeds
    rows.append({**hurdle_labels(winner), "seed": "std", **errors.std(ddof=0).to_dict()})
    return rows


def report(stage: str, rows: list[dict], sort_by: str | None = "wf_rmse") -> pd.DataFrame:
    """Prints one stage's results (best first, if sort_by is given) and labels them for the CSV."""
    table = pd.DataFrame(rows).round(3)
    print(f"\n=== {stage} ===")
    ordered = table.sort_values(sort_by) if sort_by else table
    print(ordered.to_string(index=False), flush=True)
    table.insert(0, "stage", stage)
    return table


def main():
    raw = pd.read_csv(ROOT / "data" / "retail_price.csv")
    df = build_candidate_features(raw)

    tables = [
        report("1 feature sets", feature_set_stage(raw, df)),
        report("2 model families", model_family_stage(df)),
        report("3 target and clipping", target_stage(df)),
    ]
    grid_rows, winner = hurdle_grid_stage(df)
    tables.append(report("4 hurdle grid", grid_rows))
    print(f"\nWinner on walk-forward RMSE: {winner}")
    tables.append(report("5 paired bootstrap", bootstrap_stage(df, winner), sort_by=None))
    tables.append(report("6 seed stability", seed_stage(df, winner), sort_by=None))

    path = ROOT / "reports" / "experiments_all.csv"
    pd.concat(tables).to_csv(path, index=False)
    print(f"\nSaved results -> {path}")


if __name__ == "__main__":
    main()
