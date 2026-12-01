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

# Facts about the raw dataset (data/retail_price.csv)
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

# The model's inputs, in the order it expects them: product attributes, our last
# price, log price ratios against competitors (scale-free: being 10% above a rival
# means the same for a $20 or a $300 product), each competitor's own move since
# last month, freight gaps, calendar month and trend, and category dummies.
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


def same_value(a, b) -> np.ndarray:
    """Equal up to float noise, with no relative tolerance."""
    return np.isclose(a, b, rtol=0, atol=1e-6)


def mask_own_listing_copies(raw: pd.DataFrame) -> pd.DataFrame:
    """Blanks (NaN) competitor slots whose freight exactly equals ours in the same month.

    Such a slot is our own listing, so its price is this month's price: the answer.
    We match on freight, not price: a price match would also flag real rivals sitting
    at our unchanged price, so a blank slot would itself hint at "no change".
    ``python -m src.report`` measures this.
    """
    df = raw.copy()
    for i in COMPETITORS:
        copy = same_value(df[f"fp{i}"], df["freight_price"])
        cols = [c for c in (f"comp_{i}", f"fp{i}", f"ps{i}") if c in df.columns]
        df.loc[copy, cols] = np.nan
    return df


def _sort_by_product_and_month(df: pd.DataFrame) -> pd.DataFrame:
    """A copy with month_year parsed, ordered by product and then month."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["month_year"]):
        df["month_year"] = pd.to_datetime(df["month_year"], format=DATE_FORMAT)
    return df.sort_values(["product_id", "month_year"])


def _previous_values(df: pd.DataFrame, columns: list[str], consecutive_only: bool = True) -> pd.DataFrame:
    """``columns`` as they were in the same product's previous row (``df`` sorted as above).

    Rows whose previous observation is not exactly the previous calendar month get NaN
    (the product skipped months), so "previous" always means "previous month".
    consecutive_only=False takes the previous observation however old it is.
    """
    grouped = df.groupby("product_id")
    prev_date = grouped["month_year"].shift(1)
    if consecutive_only:
        usable = prev_date == (df["month_year"] - pd.DateOffset(months=1))
    else:
        usable = prev_date.notna()
    return pd.DataFrame({column: grouped[column].shift(1).where(usable) for column in columns})


def engineer_lag_features(df: pd.DataFrame, consecutive_only: bool = True) -> pd.DataFrame:
    """Adds last month's own price and freight, and each competitor's last price, per product.

    "Last month" means the previous calendar month, matching what the dashboard asks
    the user for. consecutive_only=False is for experiments only.
    """
    df = _sort_by_product_and_month(df)
    comp_prices = [f"comp_{i}" for i in COMPETITORS]
    previous = _previous_values(df, ["unit_price", "freight_price", *comp_prices], consecutive_only)

    df["lag_unit_price"] = previous["unit_price"]
    df["lag_freight_price"] = previous["freight_price"]
    for i in COMPETITORS:
        df[f"lag_comp_{i}"] = previous[f"comp_{i}"]
    return df


def delay_competitor_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Shows every competitor as it was the month before (src/report.py only).

    This is the alternative to assuming this month's competitor prices are known
    when ours is set. Own-listing copies must be blanked first: that rule compares
    a slot with our row from the same month.
    """
    df = _sort_by_product_and_month(df)
    columns = [name for i in COMPETITORS for name in (f"comp_{i}", f"fp{i}", f"ps{i}")]
    df[columns] = _previous_values(df, columns)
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
    """Cyclical month encoding plus a linear trend counted from Jan 2017.

    ``date_col`` must already be a datetime column: the two pipelines parse their own
    inputs, because the raw data and the dashboard use different date formats.
    """
    df = df.copy()
    month = df[date_col].dt.month
    year = df[date_col].dt.year

    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["months_since_start"] = (year - START_YEAR) * 12 + (month - START_MONTH)
    return df


def month_label(months_since_start: int) -> str:
    """The months_since_start feature turned back into a date, e.g. 1 -> "Feb 2017"."""
    month = pd.Timestamp(START_YEAR, START_MONTH, 1) + pd.DateOffset(months=months_since_start)
    return f"{month:%b %Y}"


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


def engineer_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the columns that experiments/ compares but the deployed model doesn't use.

    Expects the output of engineer_lag_features (sorted by product, then month).
    The other candidates (calendar counts, listing attributes) are raw columns.
    """
    df = df.copy()
    grouped = df.groupby("product_id")
    lag = df["lag_unit_price"]

    prev_date = grouped["month_year"].shift(1)
    df["months_since_last"] = ((df["month_year"].dt.year - prev_date.dt.year) * 12
                               + df["month_year"].dt.month - prev_date.dt.month)

    for i in COMPETITORS:
        df[f"comp{i}_gap"] = lag - df[f"comp_{i}"]  # dollars, unlike comp{i}_logratio
        df[f"ps{i}_gap"] = df["product_score"] - df[f"ps{i}"]

    # Own-price history: the latest price move, and the distance from the product's average so far
    df["prev_change_pct"] = lag / grouped["unit_price"].shift(2) - 1
    df["prev_changed"] = (df["prev_change_pct"].abs() > 1e-9).astype(float)
    past_mean = grouped["unit_price"].transform(lambda s: s.shift(1).expanding().mean())
    df["lag_vs_hist"] = np.log(lag / past_mean)

    # Last month's demand
    df["lag_log_qty"] = np.log1p(grouped["qty"].shift(1))
    df["lag_customers"] = grouped["customers"].shift(1)
    return df


def build_candidate_features(raw: pd.DataFrame, consecutive_only: bool = True,
                             mask_copies: bool = True,
                             competitors_a_month_late: bool = False) -> pd.DataFrame:
    """Raw Kaggle rows -> every column experiments/ can choose from, plus the target.

    The defaults give the rows the deployed model trains on: months that follow
    the previous calendar month, with competitor slots that copy our own row
    blanked (see mask_own_listing_copies).

    The three flags are for experiments/ and src/report.py only. consecutive_only=False
    also keeps months that follow a gap in a product's history. mask_copies=False
    deliberately reproduces the leaky setup. competitors_a_month_late=True uses only
    competitor values from earlier months (see delay_competitor_columns).
    """
    df = mask_own_listing_copies(raw) if mask_copies else raw
    if competitors_a_month_late:
        df = delay_competitor_columns(df)
    df = engineer_lag_features(df, consecutive_only)
    df = engineer_competitor_features(df)
    df = engineer_temporal_features(df, date_col="month_year")
    df = encode_categories(df, category_col="product_category_name")
    df = engineer_candidate_features(df)

    # Without a previous price there is nothing to anchor the change on
    df = df.dropna(subset=["lag_unit_price", "lag_freight_price"])
    df[TARGET_COLUMN] = df["unit_price"] - df["lag_unit_price"]
    return df.sort_values(["month_year", "product_id"]).reset_index(drop=True)


def preprocess_training_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Kaggle rows -> model-ready rows (features, target, id and date)."""
    keep = ["product_id", "month_year", "unit_price"] + FEATURE_COLUMNS + [TARGET_COLUMN]
    return build_candidate_features(raw)[keep]


def preprocess_inference_data(input_dict: dict) -> pd.DataFrame:
    """A single dashboard input -> one model-ready row.

    Expected keys: selected_category, product_weight_g, product_score,
    lag_unit_price, lag_freight_price, comp_1..comp_3, fp1..fp3,
    lag_comp_1..lag_comp_3 (competitor prices last month), prediction_date
    (a date, a Timestamp or an ISO 8601 string such as "2018-08-01").

    Nothing is masked here: the user enters real competitor prices.
    """
    df = pd.DataFrame([input_dict]).rename(columns={
        "prediction_date": "date",
        "selected_category": "product_category_name",
    })
    df["date"] = pd.to_datetime(df["date"], format="ISO8601")

    df = engineer_competitor_features(df)
    df = engineer_temporal_features(df, date_col="date")
    df = encode_categories(df, category_col="product_category_name")
    return df[FEATURE_COLUMNS]
