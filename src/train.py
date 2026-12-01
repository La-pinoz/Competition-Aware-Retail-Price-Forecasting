"""Train the price-change model and write model.pkl + reports/metrics.json.

Run from the project root:
    python -m src.train
    python -m src.train --data data/retail_price.csv --out model.pkl

Two evaluations are reported:
  * walk-forward (Jan–Jun 2018): retrain on all earlier months, predict the next
    month; ~260 pooled predictions. This is the more reliable comparison.
  * holdout (Jul–Aug 2018): a single out-of-time split, ~75 rows; noisy.

The hurdle model's leaf sizes are tuned inside whatever it is trained on (see
tuned_hurdle), so neither evaluation tunes on a month it predicts.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from src.evaluate import (
    HOLDOUT_START,
    WALK_FORWARD_MONTHS,
    Persistence,
    holdout_predictions,
    regression_metrics,
    single_rf,
    walk_forward_predictions,
)
from src.features import FEATURE_COLUMNS, TARGET_COLUMN, preprocess_training_data
from src.model import CHANGE_EPS, HurdlePriceModel
from src.paths import ROOT

CV_FOLDS = 3
CV_MONTHS_PER_FOLD = 3

PARAM_GRID = {
    "clf_min_samples_leaf": [3, 6],
    "reg_min_samples_leaf": [2, 4, 8],
}

SHAP_BACKGROUND_ROWS = 100


BASELINES = {
    "persistence (no change)": Persistence(),
    "linear regression": make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
    "random forest": single_rf(),
}


class MonthWindowSplit:
    """Expanding-window cross-validation, cut on calendar months (a scikit-learn CV splitter).

    The last nine months of the data being split are cut into three blocks of three.
    Each block is scored by a model trained on every month before it. The blocks are
    counted back from the end of that data, so they never reach past it.
    Months are read from the ``months_since_start`` feature.
    """

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return CV_FOLDS

    def split(self, X, y=None, groups=None):
        month = X["months_since_start"].to_numpy()
        after_last = month.max() + 1
        for blocks_back in range(CV_FOLDS, 0, -1):
            start = after_last - blocks_back * CV_MONTHS_PER_FOLD
            end = start + CV_MONTHS_PER_FOLD
            yield np.flatnonzero(month < start), np.flatnonzero((month >= start) & (month < end))


def tuned_hurdle(random_state: int = 42) -> GridSearchCV:
    """The deployed procedure: a hurdle model that grid-searches its leaf sizes when fitted.

    The search only sees the rows passed to ``fit``. So walk_forward_predictions, which
    fits a fresh copy before each month, re-tunes before each month on earlier months only.
    """
    return GridSearchCV(HurdlePriceModel(random_state=random_state), PARAM_GRID,
                        cv=MonthWindowSplit(), scoring="neg_root_mean_squared_error")


def train_model(data_path: Path, model_path: Path, report_path: Path) -> dict:
    print(f"Loading {data_path} ...")
    df = preprocess_training_data(pd.read_csv(data_path))

    train_df = df[df["month_year"] < HOLDOUT_START].reset_index(drop=True)
    test_df = df[df["month_year"] >= HOLDOUT_START].reset_index(drop=True)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    print(f"Rows: {len(df)} | train {len(train_df)} (< {HOLDOUT_START:%b %Y}) "
          f"| holdout {len(test_df)} ({HOLDOUT_START:%b %Y} onwards)")

    # model.pkl takes its leaf sizes from this search, which never sees the holdout
    print(f"Grid search (hurdle model, {CV_FOLDS} calendar-month folds) on the pre-holdout months ...")
    search = tuned_hurdle().fit(X_train, y_train)
    print(f"Best params: {search.best_params_} | CV RMSE {-search.best_score_:.3f}")

    models = {**BASELINES, "hurdle model (deployed)": tuned_hurdle()}
    print("Evaluating (the hurdle model is re-tuned before each walk-forward month) ...")
    holdout, wf = {}, {}
    for name, model in models.items():
        holdout[name] = regression_metrics(*holdout_predictions(df, FEATURE_COLUMNS, model))
        wf[name] = regression_metrics(*walk_forward_predictions(df, FEATURE_COLUMNS, model))

    print(f"\nWalk-forward (Jan–Jun 2018, n={df['month_year'].isin(WALK_FORWARD_MONTHS).sum()}):")
    print(pd.DataFrame(wf).T.round(3).to_string())
    print(f"\nHoldout (Jul–Aug 2018, n={len(test_df)}):")
    print(pd.DataFrame(holdout).T.round(3).to_string())

    # Refit on all rows for deployment
    final_model = HurdlePriceModel(**search.best_params_).fit(df[FEATURE_COLUMNS], df[TARGET_COLUMN])
    # SHAP reference rows: fully observed ones, since dashboard inputs never have blank competitors
    complete = df[FEATURE_COLUMNS].dropna()
    background = complete.sample(min(SHAP_BACKGROUND_ROWS, len(complete)), random_state=0)

    bundle = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "shap_background": background.reset_index(drop=True),
        "sklearn_version": sklearn.__version__,
        "months_since_start_range": [
            int(df["months_since_start"].min()), int(df["months_since_start"].max())],
        "lag_unit_price_range": [
            float(df["lag_unit_price"].min()), float(df["lag_unit_price"].max())],
        "best_params": search.best_params_,
    }
    joblib.dump(bundle, model_path)

    wf_mask = df["month_year"].isin(WALK_FORWARD_MONTHS)
    report = {
        "data": data_path.name,
        "model": "HurdlePriceModel (src/model.py)",
        "rows_total": len(df),
        "rows_train": len(train_df),
        "rows_holdout": len(test_df),
        "rows_walk_forward": int(wf_mask.sum()),
        "holdout_start": f"{HOLDOUT_START:%Y-%m}",
        "holdout_zero_change_share": float((test_df[TARGET_COLUMN].abs() <= CHANGE_EPS).mean()),
        "walk_forward_zero_change_share": float((df.loc[wf_mask, TARGET_COLUMN].abs() <= CHANGE_EPS).mean()),
        "cv_rmse": float(-search.best_score_),
        "best_params": search.best_params_,
        "walk_forward": wf,
        "holdout": holdout,
        "note": "Evaluation models are tuned and trained only on months before those they predict. "
                "model.pkl uses the leaf sizes tuned on the months before the holdout "
                "(best_params) and is refit on all rows.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved model -> {model_path}\nSaved metrics -> {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "retail_price.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "model.pkl")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "metrics.json")
    args = parser.parse_args()
    train_model(args.data, args.out, args.report)


if __name__ == "__main__":
    main()
