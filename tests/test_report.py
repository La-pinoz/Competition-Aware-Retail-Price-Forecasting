"""The calculations behind the numbers that src/report.py gives the README, on hand-worked data."""
import sys

import pandas as pd
import pytest

from src.report import (
    big_move_stats,
    change_rates_by_copy_flag,
    change_split_stats,
    copy_slot_stats,
    main,
    report_differences,
)


def test_copy_slot_stats_counts_the_slots_that_copy_our_row():
    # Slot 1: rows 0, 2 and 3 have our freight. Row 1 has our price but not our freight.
    raw = pd.DataFrame({
        "product_id": ["p1", "p1", "p2", "p2"],
        "unit_price": [50.0, 50.0, 60.0, 60.0],
        "freight_price": [12.93333333, 12.93333333, 10.0, 10.0],
        "product_score": [4.0, 4.0, 3.0, 3.0],
        "comp_1": [50.0, 50.0, 60.0, 55.0], "fp1": [12.93333333, 9.0, 10.0, 10.0],
        "ps1": [4.0, 4.0, 3.5, 3.0],
        "comp_2": 70.0, "fp2": 20.0, "ps2": 4.2,
        "comp_3": 45.0, "fp3": 11.0, "ps3": 3.9,
    })
    stats = copy_slot_stats(raw)
    assert stats["comp_1"] == {
        "rows": 3, "share": 0.75, "products": 2,
        "price_matches": 2,  # row 3 charges 55, not our 60
        "score_matches": 2,  # row 2 shows a 3.5 review score, not our 3.0
    }
    assert stats["comp_2"] == stats["comp_3"] == {
        "rows": 0, "share": 0.0, "products": 0, "price_matches": 0, "score_matches": 0}


COMMITTED = {"data": "x.csv", "walk_forward": {"rmse": 7.61, "rows": 262, "seeds": [{"seed": 0}]}}


def stale(**walk_forward) -> dict:
    """COMMITTED, with some of its walk_forward entries replaced."""
    return {**COMMITTED, "walk_forward": {**COMMITTED["walk_forward"], **walk_forward}}


def test_report_differences_allows_only_small_numeric_drift():
    assert report_differences(COMMITTED, stale()) == []
    assert report_differences(COMMITTED, stale(rmse=7.65)) == []
    assert report_differences(COMMITTED, stale(rmse=7.67)) == ["/walk_forward/rmse: committed 7.61, now 7.67"]
    assert report_differences(COMMITTED, stale(rows=263)) == ["/walk_forward/rows: committed 262, now 263"]


def test_report_differences_holds_shares_to_half_a_percentage_point():
    """The README quotes these as percentages, so a few points of drift would make it wrong."""
    committed = {"p_lower_mae": 0.305}
    assert report_differences(committed, {"p_lower_mae": 0.308}) == []
    assert report_differences(committed, {"p_lower_mae": 0.35}) == [
        "/p_lower_mae: committed 0.305, now 0.35"]


def test_report_differences_flags_changed_text_and_structure():
    assert report_differences(COMMITTED, {**COMMITTED, "data": "y.csv"}) == [
        "/data: committed 'x.csv', now 'y.csv'"]
    assert report_differences(COMMITTED, stale(mae=4.1)) == ["/walk_forward: keys differ (mae)"]
    assert report_differences(stale(mae=4.1), COMMITTED) == ["/walk_forward: keys differ (mae)"]
    assert report_differences(COMMITTED, stale(seeds=[])) == [
        "/walk_forward/seeds: committed 1 items, now 0"]
    assert report_differences(COMMITTED, stale(seeds=[{"seed": 1}])) == [
        "/walk_forward/seeds/0/seed: committed 0, now 1"]


def test_checking_the_report_being_written_is_refused(tmp_path, monkeypatch, capsys):
    """It would overwrite the committed report, so a failed check would pass when rerun."""
    report = str(tmp_path / "analysis.json")
    monkeypatch.setattr(sys, "argv", ["report", "--metrics", str(tmp_path / "missing.json"),
                                      "--out", report, "--check", report])
    with pytest.raises(SystemExit):
        main()
    assert "--check needs a different --out" in capsys.readouterr().err


def two_months(product_id, new_price, comp_1, fp1) -> list[dict]:
    """A product that charged 100 in January; the February row is the one the model sees."""
    row = {"product_id": product_id, "product_category_name": "perfumery", "freight_price": 10.0,
           "qty": 1, "customers": 1, "product_weight_g": 500, "product_score": 4.0,
           "comp_2": 70.0, "comp_3": 45.0, "fp2": 20.0, "fp3": 11.0,
           "ps1": 4.0, "ps2": 4.2, "ps3": 3.9}
    january = {**row, "month_year": "01-01-2017", "unit_price": 100.0, "comp_1": 85.0, "fp1": 9.0}
    february = {**row, "month_year": "01-02-2017", "unit_price": new_price, "comp_1": comp_1, "fp1": fp1}
    return [january, february]


def test_change_rates_split_rows_by_how_the_competitor_slot_matches_ours():
    # our February freight is 10
    raw = pd.DataFrame([
        *two_months("copy, price held", new_price=100.0, comp_1=100.0, fp1=10.0),
        *two_months("copy, price raised", new_price=120.0, comp_1=120.0, fp1=10.0),
        *two_months("rival at our price", new_price=100.0, comp_1=100.0, fp1=9.0),
        *two_months("rival, price raised", new_price=130.0, comp_1=80.0, fp1=9.0),
        *two_months("rival, price cut", new_price=90.0, comp_1=80.0, fp1=9.0),
    ])
    rates = change_rates_by_copy_flag(raw)["comp_1"]
    assert rates["flagged"] == {"rows": 2, "changed_share": 0.5}
    assert rates["not_flagged"] == {"rows": 3, "changed_share": pytest.approx(2 / 3)}
    assert rates["price_match_only"] == {"rows": 1, "changed_share": 0.0}


def test_big_move_stats_scores_only_moves_of_five_dollars_or_more():
    y = [10.0, -8.0, 5.0, 2.0, 0.0, -6.0]
    pred = [4.0, -2.0, -1.0, 100.0, 100.0, -3.0]
    # Rows 0, 1, 2 and 5 are big (5 itself counts). Errors 6, -6, 6, -3; persistence errors are the moves.
    assert big_move_stats(y, pred) == pytest.approx({
        "threshold": 5.0,
        "rows": 4,
        "mean_abs_change": (10 + 8 + 5 + 6) / 4,
        "mean_abs_prediction": (4 + 2 + 1 + 3) / 4,
        "rmse": ((36 + 36 + 36 + 9) / 4) ** 0.5,
        "persistence_rmse": ((100 + 64 + 25 + 36) / 4) ** 0.5,
        "direction_accuracy": 0.75,  # only row 2 is predicted the wrong way
        "falls": 2,
        "always_fall_accuracy": 0.5,  # what guessing "down" every time would score
    })


def test_change_split_stats_separates_months_with_and_without_a_price_change():
    y = [0.0, 1e-9, 0.0, 4.0, -6.0]  # 1e-9 is float noise, not a price change
    pred = [1.0, -2.0, 0.0, 1.0, -2.0]
    stats = change_split_stats(y, pred)
    assert stats["no_change"] == pytest.approx({"rows": 3, "mean_abs_prediction": (1 + 2 + 0) / 3})
    # errors on the changed months are 3 and 4; persistence misses by the whole move, 4 and 6
    assert stats["changed"] == pytest.approx({"rows": 2, "mae": 3.5, "persistence_mae": 5.0})
