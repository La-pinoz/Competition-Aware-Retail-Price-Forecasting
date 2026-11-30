import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    mask_own_listing_copies,
    preprocess_inference_data,
    preprocess_training_data,
)


def test_training_frame_shape(raw):
    df = preprocess_training_data(raw)
    assert list(df.columns) == ["product_id", "month_year", "unit_price", *FEATURE_COLUMNS, TARGET_COLUMN]
    assert len(df) == 595
    assert df["month_year"].is_monotonic_increasing
    assert np.allclose(df["unit_price"] - df["lag_unit_price"], df[TARGET_COLUMN])


def _with_copied_slots_following_our_price(raw: pd.DataFrame, rows: pd.Series, factor: float) -> pd.DataFrame:
    """Changes our price in `rows`, and the competitor slots that copy our row along with it,
    as they would in the raw data if we had charged a different price."""
    out = raw.copy()
    for i in (1, 2, 3):
        copied = rows & np.isclose(out[f"fp{i}"], out["freight_price"], rtol=0, atol=1e-6)
        out.loc[copied, f"comp_{i}"] = out.loc[copied, "unit_price"] * factor
    out.loc[rows, "unit_price"] = out.loc[rows, "unit_price"] * factor
    return out


def test_features_do_not_depend_on_this_months_price(raw):
    """Leakage guard: if we had charged a different price this month, no feature may move.

    Only the target may change. Both earlier leaks (competitor gaps computed from the
    current price, and competitor slots that copy our own row) fail this test.
    """
    month = pd.to_datetime(raw["month_year"], format="%d-%m-%Y")
    last = month == month.max()  # next month's lags are untouched because there is no next month
    a = preprocess_training_data(raw)
    b = preprocess_training_data(_with_copied_slots_following_our_price(raw, last, 1.37))
    rows = a["month_year"] == month.max()
    assert rows.sum() > 0
    pd.testing.assert_frame_equal(a.loc[rows, FEATURE_COLUMNS], b.loc[rows, FEATURE_COLUMNS])
    assert not np.allclose(a.loc[rows, TARGET_COLUMN], b.loc[rows, TARGET_COLUMN])


def test_leak_guard_catches_unmasked_copies(raw, monkeypatch):
    """The guard above would have failed on the leaky pipeline (copies left in)."""
    import src.features as features
    monkeypatch.setattr(features, "mask_own_listing_copies", lambda df: df.copy())
    month = pd.to_datetime(raw["month_year"], format="%d-%m-%Y")
    last = month == month.max()
    a = features.preprocess_training_data(raw)
    b = features.preprocess_training_data(_with_copied_slots_following_our_price(raw, last, 1.37))
    rows = a["month_year"] == month.max()
    before = a.loc[rows, FEATURE_COLUMNS].to_numpy(float)
    after = b.loc[rows, FEATURE_COLUMNS].to_numpy(float)
    assert not np.allclose(before, after, equal_nan=True)


def test_own_listing_copies_are_masked():
    raw = pd.DataFrame({
        "unit_price": [50.0, 50.0], "freight_price": [12.93333333, 15.0],
        "comp_1": [50.0, 50.0], "fp1": [12.93333333, 9.0], "ps1": [4.0, 4.0],
        "comp_2": [70.0, 70.0], "fp2": [20.0, 20.0], "ps2": [4.2, 4.2],
        "comp_3": [45.0, 45.0], "fp3": [11.0, 11.0], "ps3": [3.9, 3.9],
    })
    out = mask_own_listing_copies(raw)
    assert out.loc[0, ["comp_1", "fp1", "ps1"]].isna().all()      # copy of our row
    assert out.loc[1, ["comp_1", "fp1", "ps1"]].notna().all()      # same price, different freight: a real rival
    assert out[["comp_2", "comp_3"]].notna().all().all()


def test_no_competitor_feature_equals_a_copy_of_our_current_price(raw):
    df = preprocess_training_data(raw)
    for i in (1, 2, 3):
        implied_comp = df["lag_unit_price"] / np.exp(df[f"comp{i}_logratio"])
        copied = np.isclose(implied_comp, df["unit_price"]) & (df[TARGET_COLUMN].abs() > 1e-6)
        # a handful of genuine matches is plausible; the leak made this ~35% of changed rows
        assert copied.mean() < 0.05, f"competitor {i}"


def test_lags_only_use_the_previous_calendar_month(raw):
    df = preprocess_training_data(raw)
    raw = raw.assign(month_year=pd.to_datetime(raw["month_year"], format="%d-%m-%Y"))
    prev = raw.assign(month_year=raw["month_year"] + pd.DateOffset(months=1))[
        ["product_id", "month_year", "unit_price"]].rename(columns={"unit_price": "expected_lag"})
    merged = df.merge(prev, on=["product_id", "month_year"], how="left")
    assert merged["expected_lag"].notna().all()
    assert np.allclose(merged["lag_unit_price"], merged["expected_lag"])


def test_inference_matches_training_features(raw):
    """The dashboard path and the training path must build identical features."""
    df = preprocess_training_data(raw)
    row = df.dropna().iloc[-1]
    src = raw.assign(month_year=pd.to_datetime(raw["month_year"], format="%d-%m-%Y"))
    cur = src[(src["product_id"] == row["product_id"]) & (src["month_year"] == row["month_year"])].iloc[0]
    prev = src[(src["product_id"] == row["product_id"])
               & (src["month_year"] == row["month_year"] - pd.DateOffset(months=1))].iloc[0]
    features = preprocess_inference_data({
        "selected_category": cur["product_category_name"],
        "product_weight_g": cur["product_weight_g"],
        "product_score": cur["product_score"],
        "lag_unit_price": prev["unit_price"],
        "lag_freight_price": prev["freight_price"],
        **{f"comp_{i}": cur[f"comp_{i}"] for i in (1, 2, 3)},
        **{f"fp{i}": cur[f"fp{i}"] for i in (1, 2, 3)},
        **{f"lag_comp_{i}": prev[f"comp_{i}"] for i in (1, 2, 3)},
        "prediction_date": cur["month_year"],
    })
    assert list(features.columns) == FEATURE_COLUMNS
    np.testing.assert_allclose(features.iloc[0].to_numpy(float), row[FEATURE_COLUMNS].to_numpy(float))


def test_unknown_category_is_rejected(dashboard_input):
    with pytest.raises(ValueError, match="Unknown product categories"):
        preprocess_inference_data({**dashboard_input, "selected_category": "toys"})
