"""The experiment-only columns from build_candidate_features, on a hand-worked price history."""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from src.features import DATE_FORMAT, FEATURE_COLUMNS, build_candidate_features


@pytest.fixture
def history() -> pd.DataFrame:
    """One product, Jan-Jun 2017 with April missing.

    In March, competitor slot 1 is a copy of our own row (same freight and price).
    """
    return pd.DataFrame({
        "product_id": "p1",
        "product_category_name": "perfumery",
        "month_year": ["01-01-2017", "01-02-2017", "01-03-2017", "01-05-2017", "01-06-2017"],
        "unit_price": [100.0, 110.0, 110.0, 120.0, 126.0],
        "freight_price": 10.0,
        "qty": [3, 7, 1, 2, 5],
        "customers": [10, 20, 30, 40, 50],
        "product_weight_g": 500,
        "product_score": 4.0,
        "comp_1": [80.0, 80.0, 110.0, 80.0, 80.0],
        "comp_2": 90.0,
        "comp_3": 150.0,
        "fp1": [1.0, 1.0, 10.0, 1.0, 1.0],
        "fp2": 2.0,
        "fp3": 3.0,
        "ps1": 3.5,
        "ps2": 4.5,
        "ps3": 4.0,
    })


def assert_columns(row: pd.Series, expected: dict):
    assert row[list(expected)].to_dict() == pytest.approx(expected, nan_ok=True)


def test_candidate_columns_on_a_worked_history(history):
    df = build_candidate_features(history)
    # May is dropped: April is missing, so it has no previous-month price
    assert list(df["month_year"].dt.month) == [2, 3, 6]
    assert list(df["months_since_last"]) == [1, 1, 1]
    assert list(df["price_diff"]) == [10.0, 0.0, 6.0]

    february, june = df.iloc[0], df.iloc[2]
    assert_columns(february, {
        "comp1_gap": 100 - 80, "comp3_gap": 100 - 150,
        "ps1_gap": 0.5, "ps2_gap": -0.5, "ps3_gap": 0.0,
        "prev_change_pct": np.nan, "prev_changed": 0.0,  # no earlier price to compare with
        "lag_vs_hist": 0.0,
        "lag_log_qty": np.log(1 + 3), "lag_customers": 10,
    })
    assert_columns(june, {
        # the change before May is measured from March, the observation before it
        "prev_change_pct": 120 / 110 - 1, "prev_changed": 1.0,
        "lag_vs_hist": np.log(120 / 110),  # 110 is the average of 100, 110, 110, 120
        "lag_log_qty": np.log(1 + 2), "lag_customers": 40,
    })


def test_keeping_gap_rows_lags_the_previous_observation(history):
    df = build_candidate_features(history, consecutive_only=False)
    assert list(df["month_year"].dt.month) == [2, 3, 5, 6]
    may = df.iloc[2]
    assert_columns(may, {"months_since_last": 2, "lag_unit_price": 110.0, "price_diff": 10.0})


def test_copied_competitor_slot_is_blanked_unless_masking_is_off(history):
    march = build_candidate_features(history).iloc[1]
    assert_columns(march, {"comp1_gap": np.nan, "comp1_logratio": np.nan, "ps1_gap": np.nan})

    leaky_march = build_candidate_features(history, mask_copies=False).iloc[1]
    assert_columns(leaky_march, {
        "comp1_gap": 0.0,  # last price 110 vs the "competitor" at 110, which is this month's price
        "comp1_logratio": 0.0,
        "ps1_gap": 0.5,
    })


def test_competitors_a_month_late_shows_each_slot_as_it_was_last_month(history):
    history["comp_2"] = [90.0, 99.0, 95.0, 90.0, 85.0]
    # February's slot 3 is a copy of our February row: 12 is our freight in that month only
    history.loc[1, ["freight_price", "fp3", "comp_3"]] = [12.0, 12.0, 110.0]
    df = build_candidate_features(history, competitors_a_month_late=True)

    # Same product-months and targets as with this month's competitors
    assert list(df["month_year"].dt.month) == [2, 3, 6]
    assert list(df["price_diff"]) == [10.0, 0.0, 6.0]

    february, march, june = (df.iloc[i] for i in range(3))
    assert_columns(february, {
        "comp2_logratio": np.log(100 / 90),  # January's 90
        "fp2_gap": 10 - 2,
        "comp2_moved": np.nan,  # would need December's price
    })
    assert_columns(march, {
        "comp2_logratio": np.log(110 / 99),  # February's 99
        "comp2_moved": np.log(99 / 90),  # January to February
        "comp3_logratio": np.nan, "fp3_gap": np.nan,  # blanked as a copy of February's row
    })
    assert_columns(june, {
        "comp2_logratio": np.log(120 / 90),  # May's 90
        "comp2_moved": np.nan,  # April is missing, so May has no move to show
    })


def test_with_competitors_a_month_late_no_feature_uses_this_months_competitors(raw):
    month = pd.to_datetime(raw["month_year"], format=DATE_FORMAT)
    last = month == month.max()
    changed = raw.copy()
    changed.loc[last, ["comp_1", "comp_2", "comp_3"]] *= 1.5
    changed.loc[last, ["fp1", "fp2", "fp3"]] += 7

    late = partial(build_candidate_features, competitors_a_month_late=True)
    pd.testing.assert_frame_equal(late(raw)[FEATURE_COLUMNS], late(changed)[FEATURE_COLUMNS])
    # ... whereas the deployed features do use them
    assert not build_candidate_features(raw)[FEATURE_COLUMNS].equals(
        build_candidate_features(changed)[FEATURE_COLUMNS])


def test_candidate_columns_do_not_depend_on_this_months_price_or_demand(reprice_last_month):
    """The leakage guard of test_features.py, extended to the columns only experiments use."""
    candidates = [*FEATURE_COLUMNS,
                  *(f"comp{i}_gap" for i in (1, 2, 3)), *(f"ps{i}_gap" for i in (1, 2, 3)),
                  "prev_change_pct", "prev_changed", "lag_vs_hist", "lag_log_qty", "lag_customers",
                  "months_since_last"]
    for consecutive_only in (True, False):
        pipeline = partial(build_candidate_features, consecutive_only=consecutive_only)
        before, after, rows = reprice_last_month(pipeline)
        pd.testing.assert_frame_equal(before.loc[rows, candidates], after.loc[rows, candidates])
