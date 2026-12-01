"""Compute the numbers README.md quotes that src.train and experiments/ don't produce.

Run from the project root, after src.train (writes reports/analysis.json and prints it):
    python -m src.report
CI adds --check reports/analysis.json (writing --out elsewhere), which fails if the
committed report is out of date.

Everything under "walk_forward" is about the deployed procedure (src.train.tuned_hurdle):
the hurdle model, with its leaf sizes re-tuned before each month on earlier months only.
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
from src.model import CHANGE_EPS
from src.paths import ROOT
from src.train import tuned_hurdle

# How far a number may drift between runs or platforms (CI allows metrics.json the same)
TOLERANCE = 0.05
# ... and a number no bigger than 1: mostly shares and probabilities, which the README
# quotes as percentages, so 0.05 would let them move 5 points unnoticed
SMALL_NUMBER_TOLERANCE = 0.005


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


def walk_forward_report(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    """What lies behind the deployed model's walk-forward score."""
    y, pred, lag = walk_forward_predictions(df, FEATURE_COLUMNS, tuned_hurdle())

    def predicted_changes(model, frame=df):
        actual, predicted, _ = walk_forward_predictions(frame, FEATURE_COLUMNS, model)
        assert np.array_equal(actual, y), "every run must score the same product-months"
        return predicted

    def errors(predicted):
        metrics = regression_metrics(y, predicted, lag)
        return {name: metrics[name] for name in ("rmse", "mae")}

    references = {"persistence": predicted_changes(Persistence()),
                  "random forest": predicted_changes(single_rf())}
    # The leak put back: the same procedure with the copied competitor slots left in
    leaky_pred = predicted_changes(tuned_hurdle(), build_candidate_features(raw, mask_copies=False))
    # The other assumption: competitor prices only become known a month later
    late_pred = predicted_changes(tuned_hurdle(),
                                  build_candidate_features(raw, competitors_a_month_late=True))

    def against_persistence(predicted):
        cut = 1 - errors(predicted)["rmse"] / errors(references["persistence"])["rmse"]
        return {**errors(predicted), "rmse_cut_vs_persistence": cut}

    runs = [{"seed": seed, **errors(predicted_changes(tuned_hurdle(random_state=seed)))}
            for seed in SEEDS]
    spread = pd.DataFrame(runs)[["rmse", "mae"]]

    return {
        "rows": len(y),
        "persistence": errors(references["persistence"]),
        "copies_blanked": against_persistence(pred),  # the deployed setup
        "copies_left_in": against_persistence(leaky_pred),
        "competitors_a_month_late": against_persistence(late_pred),
        "big_moves": big_move_stats(y, pred),
        "by_change": change_split_stats(y, pred),
        "bootstrap_deployed_vs": {
            name: paired_bootstrap(y, pred, reference)
            for name, reference in {**references, "competitors a month late": late_pred}.items()},
        # population standard deviation over the seeds, as in experiments/
        "seeds": {"runs": runs, "mean": spread.mean().to_dict(), "std": spread.std(ddof=0).to_dict()},
    }


def build_report(raw: pd.DataFrame) -> dict:
    df = preprocess_training_data(raw)
    return {
        "data": data_summary(raw, df),
        "copied_slots": copy_slot_stats(raw),  # raw rows
        "change_rates_by_copy_flag": change_rates_by_copy_flag(raw),  # modelled rows
        "walk_forward": walk_forward_report(raw, df),
    }


def report_differences(committed, fresh, path: str = "") -> list[str]:
    """Where a fresh report disagrees with the committed one, one line per disagreement.

    Numbers may drift by up to TOLERANCE, or SMALL_NUMBER_TOLERANCE if the committed
    one is no bigger than 1. Everything else, including which entries exist, must
    match exactly.
    """
    if isinstance(committed, dict) and isinstance(fresh, dict):
        if committed.keys() != fresh.keys():
            return [f"{path}: keys differ ({', '.join(sorted(committed.keys() ^ fresh.keys()))})"]
        pairs = [(key, committed[key], fresh[key]) for key in committed]
    elif isinstance(committed, list) and isinstance(fresh, list):
        if len(committed) != len(fresh):
            return [f"{path}: committed {len(committed)} items, now {len(fresh)}"]
        pairs = list(zip(range(len(fresh)), committed, fresh, strict=True))
    else:
        if isinstance(committed, (int, float)) and isinstance(fresh, (int, float)):
            limit = SMALL_NUMBER_TOLERANCE if abs(committed) <= 1 else TOLERANCE
            same = abs(committed - fresh) <= limit
        else:
            same = committed == fresh
        return [] if same else [f"{path}: committed {committed!r}, now {fresh!r}"]
    return [line for key, old, new in pairs for line in report_differences(old, new, f"{path}/{key}")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "retail_price.csv")
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "analysis.json")
    parser.add_argument("--check", type=Path,
                        help="a committed report; exit with an error if the new one differs from it")
    args = parser.parse_args()
    if args.check and args.check.resolve() == args.out.resolve():
        parser.error("--check needs a different --out; writing there would overwrite the report "
                     "being checked")

    metrics = json.loads(args.metrics.read_text())
    # Read before the slow part, so that a wrong path fails at once
    committed = json.loads(args.check.read_text()) if args.check else None
    report = build_report(pd.read_csv(args.data))

    # The README quotes both files, so they must describe the same model
    rmse = report["walk_forward"]["copies_blanked"]["rmse"]
    trained = metrics["walk_forward"]["hurdle model (deployed)"]["rmse"]
    if abs(rmse - trained) > TOLERANCE:
        raise SystemExit(f"{args.metrics} is out of date (RMSE {trained:.3f}, now {rmse:.3f}); "
                         "run `python -m src.train` first.")

    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"\nSaved report -> {args.out}")

    if args.check:
        differences = report_differences(committed, json.loads(text))
        if differences:
            raise SystemExit("\n".join([f"{args.check} is out of date:", *differences]))
        print(f"{args.check} is up to date")


if __name__ == "__main__":
    main()
