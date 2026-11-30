"""Feature engineering shared by training (src/train.py) and inference (src/predict.py).

Leakage rule: every feature must be knowable *before* the month being priced.
That means our own price/freight enter only as last month's values
(``lag_unit_price`` / ``lag_freight_price``), while competitor prices and
freight for the target month (``comp_i`` / ``fp_i``) are treated as observed
market inputs. The target is the month-over-month change in our unit price.

Second leak: some competitor slots in the raw data are copies of our own
current-month row. Training blanks them (mask_own_listing_copies).
"""
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants derived from the raw dataset (data/retail_price.csv)
# --------------------------------------------------------------------------
DATE_FORMAT = "%d-%m-%Y"
START_YEAR = 2017
START_MONTH = 1  # first month present in the raw data (Jan 2017)
BASELINE_CATEGORY = "bed_bath_table"

CATEGORIES = [
    "bed_bath_table",
    "computers_accessories",
    "consoles_games",
    "cool_stuff",
    "furniture_decor",
    "garden_tools",
    "health_beauty",
    "perfumery",
    "watches_gifts",
]

CAT_COLUMNS = [f"cat_{c}" for c in CATEGORIES if c != BASELINE_CATEGORY]
COMPETITORS = (1, 2, 3)

# The exact feature order expected by the model. Competitor prices enter as
# log ratios (scale-free: being 10% above a rival means the same for a $20 or
# a $300 product), which beat raw dollar gaps in experiments/. Each
# competitor's own move since last month (comp{i}_moved) helped too.
FEATURE_COLUMNS = [
    "product_weight_g", "product_score",
    "lag_unit_price",
    "comp1_logratio", "comp2_logratio", "comp3_logratio",
    "comp_min_logratio", "comp_mean_logratio",
    "comp1_moved", "comp2_moved", "comp3_moved",
    "fp1_gap", "fp2_gap", "fp3_gap",
    "month_sin", "month_cos", "months_since_start",
] + CAT_COLUMNS

TARGET_COLUMN = "price_diff"

# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def mask_own_listing_copies(raw: pd.DataFrame) -> pd.DataFrame:
    """Blanks competitor slots that are a copy of our own row for that month.

    In the Kaggle data a "competitor" slot often holds our own listing: its price,
    freight and review score match ours for the *same* month, to every decimal
    (freight is a per-order average such as 12.93333333, so this can't happen by
    chance). It affects 25-33% of slots per competitor. Left in, it hands the model
    this month's price, i.e. the answer.

    A slot is flagged when its freight equals ours to every decimal. In this data
    that flags exactly the slots whose price matches too, and it keeps the
    features independent of our current price, so the flag can't carry the
    answer (P(change) is 0.43-0.47 for flagged rows vs 0.48-0.50 for the rest).
    Matching on price would not be safe: it would also flag real competitors
    sitting at our unchanged price, so "missing" would itself hint at "no change".

    Training only. On the dashboard the user enters real competitor prices.
    Flagged values become NaN; the random forests handle missing values natively
    and min/mean competitor features use whichever competitors remain.
    """
    df = raw.copy()
    for i in COMPETITORS:
        copy = np.isclose(df[f"fp{i}"], df["freight_price"], rtol=0, atol=1e-6)
        cols = [c for c in (f"comp_{i}", f"fp{i}", f"ps{i}") if c in df.columns]
        df.loc[copy, cols] = np.nan
    return df


def engineer_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds last month's own price and freight, and each competitor's last price, per product.

    Rows whose previous observation is not exactly the previous calendar month
    get NaN lags (the product skipped months), so "lag" always means
    "previous month", matching what the dashboard asks the user for.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["month_year"]):
        df["month_year"] = pd.to_datetime(df["month_year"], format=DATE_FORMAT)

    df = df.sort_values(["product_id", "month_year"])
    grouped = df.groupby("product_id")
    prev_date = grouped["month_year"].shift(1)
    consecutive = prev_date == (df["month_year"] - pd.DateOffset(months=1))

    df["lag_unit_price"] = grouped["unit_price"].shift(1).where(consecutive)
    df["lag_freight_price"] = grouped["freight_price"].shift(1).where(consecutive)
    for i in COMPETITORS:
        df[f"lag_comp_{i}"] = grouped[f"comp_{i}"].shift(1).where(consecutive)
    return df


def engineer_competitor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Our last price/freight vs each competitor's current price/freight.

    comp{i}_logratio = log(our last price / competitor i's price): > 0 means we were dearer.
    comp{i}_moved    = log(competitor i's price / its price last month): > 0 means they raised it.
    """
    df = df.copy()
    lag = df["lag_unit_price"]
    comp_cols = [f"comp_{i}" for i in COMPETITORS]
    for i in COMPETITORS:
        df[f"comp{i}_logratio"] = np.log(lag / df[f"comp_{i}"])
        df[f"fp{i}_gap"] = df["lag_freight_price"] - df[f"fp{i}"]
        df[f"comp{i}_moved"] = np.log(df[f"comp_{i}"] / df[f"lag_comp_{i}"])
    df["comp_min_logratio"] = np.log(lag / df[comp_cols].min(axis=1))
    df["comp_mean_logratio"] = np.log(lag / df[comp_cols].mean(axis=1))
    return df


def engineer_temporal_features(df: pd.DataFrame, date_col: str = "month_year") -> pd.DataFrame:
    """Cyclical month encoding plus a linear trend counted from Jan 2017."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col])

    month = df[date_col].dt.month
    year = df[date_col].dt.year

    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["months_since_start"] = (year - START_YEAR) * 12 + (month - START_MONTH)
    return df


def encode_categories(df: pd.DataFrame, category_col: str = "product_category_name") -> pd.DataFrame:
    """Fixed one-hot encoding (drop-first on BASELINE_CATEGORY)."""
    df = df.copy()
    unknown = set(df[category_col]) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown product categories: {sorted(unknown)}")
    for category in CATEGORIES:
        if category != BASELINE_CATEGORY:
            df[f"cat_{category}"] = (df[category_col] == category).astype(int)
    return df

# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------


def preprocess_training_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Kaggle rows -> model-ready rows (features, target, id and date).

    Drops each product's first month and any month that follows a gap,
    since those have no previous-month price to anchor on. Competitor slots
    that copy our own row are blanked first (see mask_own_listing_copies).
    """
    df = engineer_lag_features(mask_own_listing_copies(raw))
    df = engineer_competitor_features(df)
    df = engineer_temporal_features(df, date_col="month_year")
    df = encode_categories(df, category_col="product_category_name")

    df = df.dropna(subset=["lag_unit_price", "lag_freight_price"])
    df[TARGET_COLUMN] = df["unit_price"] - df["lag_unit_price"]

    keep = ["product_id", "month_year", "unit_price"] + FEATURE_COLUMNS + [TARGET_COLUMN]
    return df[keep].sort_values(["month_year", "product_id"]).reset_index(drop=True)


def preprocess_inference_data(input_dict: dict) -> pd.DataFrame:
    """A single dashboard input -> one model-ready row.

    Expected keys: selected_category, product_weight_g, product_score,
    lag_unit_price, lag_freight_price, comp_1..comp_3, fp1..fp3,
    lag_comp_1..lag_comp_3 (competitor prices last month), prediction_date.
    """
    df = pd.DataFrame([input_dict]).rename(columns={
        "prediction_date": "date",
        "selected_category": "product_category_name",
    })
    df["date"] = pd.to_datetime(df["date"])

    df = engineer_competitor_features(df)
    df = engineer_temporal_features(df, date_col="date")
    df = encode_categories(df, category_col="product_category_name")
    return df[FEATURE_COLUMNS]
