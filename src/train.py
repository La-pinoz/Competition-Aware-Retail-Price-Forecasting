"""Train the price-change model and write model.pkl + reports/metrics.json.

Run from the project root:
    python -m src.train
    python -m src.train --data data/retail_price.csv --out model.pkl

Two evaluations are reported:
  * walk-forward (Jan–Jun 2018): retrain on all earlier months, predict the next
    month; ~260 pooled predictions. This is the more reliable comparison.
  * holdout (Jul–Aug 2018): a single out-of-time split, ~75 rows; noisy.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from src.features import FEATURE_COLUMNS, TARGET_COLUMN, preprocess_training_data
from src.model import HurdlePriceModel

ROOT = Path(__file__).resolve().parents[1]

HOLDOUT_START = pd.Timestamp("2018-07-01")
WALK_FORWARD_MONTHS = pd.date_range("2018-01-01", "2018-06-01", freq="MS")

# Expanding-window CV inside the training period, cut on calendar months.
CV_WINDOWS = [
    (pd.Timestamp("2017-10-01"), pd.Timestamp("2018-01-01")),
    (pd.Timestamp("2018-01-01"), pd.Timestamp("2018-04-01")),
    (pd.Timestamp("2018-04-01"), pd.Timestamp("2018-07-01")),
]

PARAM_GRID = {
    "clf_min_samples_leaf": [3, 6],
    "reg_min_samples_leaf": [2, 4, 8],
}

SHAP_BACKGROUND_ROWS = 100


class _Persistence:
    """'Keep last month's price' baseline."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


BASELINES = {
    "persistence (no change)": _Persistence(),
    "linear regression": make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
    "previous model (single random forest)": RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_leaf=4, min_samples_split=10,
        random_state=42, n_jobs=-1),
}


def month_folds(dates: pd.Series):
    dates = dates.reset_index(drop=True)
    for start, end in CV_WINDOWS:
        yield np.flatnonzero(dates < start), np.flatnonzero((dates >= start) & (dates < end))


def regression_metrics(y_true, y_pred, lag_price) -> dict:
    y_true, y_pred, lag_price = map(np.asarray, (y_true, y_pred, lag_price))
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_final_price": float(pearsonr(lag_price + y_true, lag_price + y_pred)[0]),
    }


def walk_forward(df: pd.DataFrame, model) -> dict:
    ys, ps, lags = [], [], []
    for month in WALK_FORWARD_MONTHS:
        train, test = df[df["month_year"] < month], df[df["month_year"] == month]
        fitted = clone(model) if hasattr(model, "get_params") else model
        fitted.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
        ys.append(test[TARGET_COLUMN].to_numpy())
        ps.append(fitted.predict(test[FEATURE_COLUMNS]))
        lags.append(test["lag_unit_price"].to_numpy())
    return regression_metrics(np.concatenate(ys), np.concatenate(ps), np.concatenate(lags))


def train_model(data_path: Path, model_path: Path, report_path: Path) -> dict:
    print(f"Loading {data_path} ...")
    df = preprocess_training_data(pd.read_csv(data_path))

    train_df = df[df["month_year"] < HOLDOUT_START].reset_index(drop=True)
    test_df = df[df["month_year"] >= HOLDOUT_START].reset_index(drop=True)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]
    print(f"Rows: {len(df)} | train {len(train_df)} (< {HOLDOUT_START:%b %Y}) "
          f"| holdout {len(test_df)} ({HOLDOUT_START:%b %Y} onwards)")

    print("Grid search (hurdle model, 3 calendar-month folds) ...")
    search = GridSearchCV(HurdlePriceModel(), PARAM_GRID,
                          cv=list(month_folds(train_df["month_year"])),
                          scoring="neg_root_mean_squared_error")
    search.fit(X_train, y_train)
    print(f"Best params: {search.best_params_} | CV RMSE {-search.best_score_:.3f}")

    models = {**BASELINES, "hurdle model (deployed)": HurdlePriceModel(**search.best_params_)}
    holdout, wf = {}, {}
    for name, model in models.items():
        fitted = clone(model) if hasattr(model, "get_params") else model
        fitted.fit(X_train, y_train)
        holdout[name] = regression_metrics(y_test, fitted.predict(X_test), X_test["lag_unit_price"])
        wf[name] = walk_forward(df, model)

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
        "holdout_zero_change_share": float((y_test == 0).mean()),
        "walk_forward_zero_change_share": float((df.loc[wf_mask, TARGET_COLUMN] == 0).mean()),
        "cv_rmse": float(-search.best_score_),
        "best_params": search.best_params_,
        "walk_forward": wf,
        "holdout": holdout,
        "note": "Evaluation models are trained only on months before those they predict; "
                "model.pkl is the same configuration refit on all rows.",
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
