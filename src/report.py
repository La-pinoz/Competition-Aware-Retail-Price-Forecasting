"""Compute the numbers README.md quotes that src.train and experiments/ don't produce.

Run from the project root, after src.train (writes reports/analysis.json and prints it):
    python -m src.report

Everything under "walk_forward" is about the deployed configuration: the hurdle model
with the leaf sizes that src.train saved in reports/metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.evaluate import (
    SEEDS,
    Persistence,
    paired_bootstrap,
    regression_metrics,
    single_rf,
    walk_forward_predictions,
)
from src.features import (
    COMPETITORS,
    DATE_FORMAT,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_candidate_features,
    mask_own_listing_copies,
    preprocess_training_data,
    same_value,
)
from src.model import CHANGE_EPS, HurdlePriceModel
from src.paths import ROOT


def copy_slot_stats(raw: pd.DataFrame) -> dict:
    """For each competitor slot: how often mask_own_listing_copies blanks it, and what else matches."""
    masked = mask_own_listing_copies(raw)
    stats = {}
    for i in COMPETITORS:
        copied = masked[f"comp_{i}"].isna()
        rows = raw[copied]
        stats[f"comp_{i}"] = {
            "rows": int(copied.sum()),
            "share": float(copied.mean()),
            "products": int(rows["product_id"].nunique()),
            "price_matches": int(same_value(rows[f"comp_{i}"], rows["unit_price"]).sum()),
            "score_matches": int(same_value(rows[f"ps{i}"], rows["product_score"]).sum()),
        }
    return stats


def change_rates_by_copy_flag(raw: pd.DataFrame) -> dict:
    """Share of modelled rows whose price changed, split by how each competitor slot matches ours.

    "flagged" slots are the ones mask_own_listing_copies blanks (freight match).
    "price_match_only" slots show our price but not our freight: matching on price would
    blank them too.
    """
    blanked = build_candidate_features(raw)
    as_recorded = build_candidate_features(raw, mask_copies=False)  # the same rows, nothing blanked
    changed = blanked[TARGET_COLUMN].abs() > CHANGE_EPS

    def group(rows):
        return {"rows": int(rows.sum()), "changed_share": float(changed[rows].mean())}

    rates = {}
    for i in COMPETITORS:
        flagged = blanked[f"comp_{i}"].isna()
        same_price = same_value(as_recorded[f"comp_{i}"], as_recorded["unit_price"])
        rates[f"comp_{i}"] = {"flagged": group(flagged), "not_flagged": group(~flagged),
                              "price_match_only": group(same_price & ~flagged)}
    return rates


def big_move_stats(y, pred, threshold: float = 5.0) -> dict:
    """Sizes, errors and direction on the months whose price moved by ``threshold`` dollars or more.

    direction_accuracy is the share of those months where the predicted change has the
    right sign. Compare it with always_fall_accuracy, not with 50%: most big moves in
    this data are price cuts.
    """
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    big = np.abs(y) >= threshold
    return {
        "threshold": threshold,
        "rows": int(big.sum()),
        "mean_abs_change": float(np.abs(y[big]).mean()),
        "mean_abs_prediction": float(np.abs(pred[big]).mean()),
        "rmse": float(root_mean_squared_error(y[big], pred[big])),
        "persistence_rmse": float(root_mean_squared_error(y[big], np.zeros(big.sum()))),
        "direction_accuracy": float(np.mean(np.sign(pred[big]) == np.sign(y[big]))),
        "falls": int((y[big] < 0).sum()),
        "always_fall_accuracy": float(np.mean(y[big] < 0)),
    }


def change_split_stats(y, pred) -> dict:
    """Errors split by whether the price actually changed.

    On unchanged months persistence is exactly right, so every dollar the model
    predicts there is error.
    """
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    changed = np.abs(y) > CHANGE_EPS
    return {
        "no_change": {"rows": int((~changed).sum()),
                      "mean_abs_prediction": float(np.abs(pred[~changed]).mean())},
        "changed": {"rows": int(changed.sum()),
                    "mae": float(mean_absolute_error(y[changed], pred[changed])),
                    "persistence_mae": float(np.abs(y[changed]).mean())},
    }


def data_summary(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Size of the raw data and of the modelled rows ``df``."""
    months = pd.to_datetime(raw["month_year"], format=DATE_FORMAT)
    return {
        "raw_rows": len(raw),
        "products": int(raw["product_id"].nunique()),
        "categories": int(raw["product_category_name"].nunique()),
        "months": int(months.nunique()),
        "first_month": f"{months.min():%Y-%m}",
        "last_month": f"{months.max():%Y-%m}",
        "modelled_rows": len(df),
        "modelled_months": int(df["month_year"].nunique()),
        "zero_change_share": float((df[TARGET_COLUMN].abs() <= CHANGE_EPS).mean()),
    }


def walk_forward_report(raw: pd.DataFrame, df: pd.DataFrame, params: dict) -> dict:
    """What lies behind the deployed model's walk-forward score."""
    y, pred, lag = walk_forward_predictions(df, FEATURE_COLUMNS, HurdlePriceModel(**params))

    def predicted_changes(model, frame=df):
        actual, predicted, _ = walk_forward_predictions(frame, FEATURE_COLUMNS, model)
        assert np.array_equal(actual, y), "every run must score the same product-months"
        return predicted

    def errors(predicted):
        metrics = regression_metrics(y, predicted, lag)
        return {name: metrics[name] for name in ("rmse", "mae")}

    references = {"persistence": predicted_changes(Persistence()),
                  "random forest": predicted_changes(single_rf())}
    # The leak put back: the same configuration with the copied competitor slots left in
    leaky_pred = predicted_changes(HurdlePriceModel(**params),
                                   build_candidate_features(raw, mask_copies=False))

    def against_persistence(predicted):
        cut = 1 - errors(predicted)["rmse"] / errors(references["persistence"])["rmse"]
        return {**errors(predicted), "rmse_cut_vs_persistence": cut}

    runs = [{"seed": seed, **errors(predicted_changes(HurdlePriceModel(**params, random_state=seed)))}
            for seed in SEEDS]
    spread = pd.DataFrame(runs)[["rmse", "mae"]]

    return {
        "params": params,
        "rows": len(y),
        "persistence": errors(references["persistence"]),
        "copies_blanked": against_persistence(pred),  # the deployed setup
        "copies_left_in": against_persistence(leaky_pred),
        "big_moves": big_move_stats(y, pred),
        "by_change": change_split_stats(y, pred),
        "bootstrap_deployed_vs": {name: paired_bootstrap(y, pred, reference)
                                  for name, reference in references.items()},
        # population standard deviation over the seeds, as in experiments/
        "seeds": {"runs": runs, "mean": spread.mean().to_dict(), "std": spread.std(ddof=0).to_dict()},
    }


def build_report(raw: pd.DataFrame, params: dict) -> dict:
    df = preprocess_training_data(raw)
    return {
        "data": data_summary(raw, df),
        "copied_slots": copy_slot_stats(raw),  # raw rows
        "change_rates_by_copy_flag": change_rates_by_copy_flag(raw),  # modelled rows
        "walk_forward": walk_forward_report(raw, df, params),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "retail_price.csv")
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "analysis.json")
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text())
    report = build_report(pd.read_csv(args.data), metrics["best_params"])

    # The README quotes both files, so they must describe the same model (same tolerance as CI)
    rmse = report["walk_forward"]["copies_blanked"]["rmse"]
    trained = metrics["walk_forward"]["hurdle model (deployed)"]["rmse"]
    if abs(rmse - trained) >= 0.05:
        raise SystemExit(f"{args.metrics} is out of date (RMSE {trained:.3f}, now {rmse:.3f}); "
                         "run `python -m src.train` first.")

    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
