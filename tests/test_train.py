"""The cross-validation that src/train.py tunes with."""
import numpy as np
import pandas as pd

from src.train import MonthWindowSplit


def months_in_folds(months) -> list[tuple[list[int], list[int]]]:
    """For each fold: the months it trains on and the months it is scored on."""
    X = pd.DataFrame({"months_since_start": months})
    return [tuple(sorted(set(X["months_since_start"].iloc[rows].tolist())) for rows in fold)
            for fold in MonthWindowSplit().split(X)]


def test_cv_scores_the_last_three_quarters_each_from_all_earlier_months():
    # Feb 2017 - Jun 2018 (months 1-17), two rows a month, in no particular order
    months = np.random.default_rng(0).permutation(np.repeat(np.arange(1, 18), 2))
    assert months_in_folds(months) == [
        (list(range(1, 9)), [9, 10, 11]),    # scored on Oct - Dec 2017
        (list(range(1, 12)), [12, 13, 14]),  # scored on Jan - Mar 2018
        (list(range(1, 15)), [15, 16, 17]),  # scored on Apr - Jun 2018
    ]
    assert MonthWindowSplit().get_n_splits() == 3


def test_cv_windows_end_where_the_training_data_ends():
    """The history before Jan 2018 (months 1-11) must be tuned without looking past Dec 2017."""
    assert [scored for _, scored in months_in_folds(np.arange(1, 12))] == [[3, 4, 5], [6, 7, 8], [9, 10, 11]]
