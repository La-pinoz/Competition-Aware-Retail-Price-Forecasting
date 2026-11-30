import datetime
import json
from pathlib import Path

import matplotlib.pyplot as plt
import shap
import streamlit as st

from src.features import CATEGORIES
from src.predict import load_prediction_model, make_prediction

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Price Optimizer", layout="wide")


@st.cache_resource
def get_model():
    return load_prediction_model(ROOT / "model.pkl")


@st.cache_data
def get_metrics():
    path = ROOT / "reports" / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


bundle = get_model()

st.title("🏷️ Price Optimization Dashboard")
st.caption(
    "Enter last month's price and this month's competitor prices, then click "
    "**Calculate Recommended Price**. The model predicts the month-over-month "
    "change in unit price and explains it with SHAP."
)

# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
st.sidebar.header("Inputs")
selected_category = st.sidebar.selectbox("Product Category", CATEGORIES)

st.sidebar.subheader("Product")
product_weight_g = st.sidebar.number_input("Product Weight (g)", min_value=0, value=950, step=50)
product_score = st.sidebar.number_input(
    "Product Score", min_value=0.0, max_value=5.0, value=4.1, step=0.1, format="%.1f")

st.sidebar.subheader("Our previous month")
lag_unit_price = st.sidebar.number_input(
    "Unit Price last month", min_value=0.01, value=89.90, step=1.0, format="%.2f")
lag_freight_price = st.sidebar.number_input(
    "Freight Price last month", min_value=0.0, value=17.50, step=0.5, format="%.2f")

st.sidebar.subheader("Competitors this month")
comp = {}
for i in (1, 2, 3):
    c1, c2 = st.sidebar.columns(2)
    comp[f"comp_{i}"] = c1.number_input(
        f"Comp {i} price", min_value=0.01, value=89.90, step=1.0, format="%.2f")
    comp[f"fp{i}"] = c2.number_input(
        f"Comp {i} freight", min_value=0.0, value=17.50, step=0.5, format="%.2f")

st.sidebar.subheader("Competitors last month")
for i in (1, 2, 3):
    comp[f"lag_comp_{i}"] = st.sidebar.number_input(
        f"Comp {i} price last month", min_value=0.01, value=89.90, step=1.0, format="%.2f",
        help="Leave equal to this month's price if unknown (= no competitor move).")

st.sidebar.subheader("Timing")
prediction_date = st.sidebar.date_input("Month to price", value=datetime.date(2018, 8, 1))

calculate_clicked = st.sidebar.button("Calculate Recommended Price", type="primary")

# --------------------------------------------------------------------------
# Prediction + explanation
# --------------------------------------------------------------------------
if calculate_clicked:
    raw_input = {
        "selected_category": selected_category,
        "product_weight_g": product_weight_g,
        "product_score": product_score,
        "lag_unit_price": lag_unit_price,
        "lag_freight_price": lag_freight_price,
        **comp,
        "prediction_date": prediction_date,
    }
    price, change, explanation, _, notes, p_change = make_prediction(bundle, raw_input)

    for note in notes:
        st.warning(note)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Last Month's Price", f"${lag_unit_price:,.2f}")
    col2.metric("Chance of a Price Change", f"{p_change:.0%}")
    col3.metric("Expected Change", f"${change:+,.2f}")
    col4.metric("Recommended Unit Price", f"${price:,.2f}")

    st.divider()
    st.subheader("Why this change? (SHAP)")
    st.caption("Each bar shows how a feature pushed the expected *price change* (in $) "
               "up or down from the model's average over typical products. Competitor "
               "features are log ratios: `comp_logratio` = log(our last price / competitor price), "
               "positive when we were more expensive; `comp_moved` = log(competitor price / their "
               "price last month), positive when they raised it.")
    fig = plt.figure()
    shap.plots.waterfall(explanation, show=False)
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Fill in the inputs on the left and click **Calculate Recommended Price**.")


def metrics_table(results: dict) -> str:
    rows = [f"| {name} | {m['rmse']:.2f} | {m['mae']:.2f} |" for name, m in results.items()]
    return "\n".join(["| Model | RMSE | MAE |", "|---|---|---|", *rows])


metrics = get_metrics()
if metrics:
    with st.expander("How reliable is this model?"):
        st.markdown(
            "Target = month-over-month change in unit price ($). Every model is scored only on "
            "months it was not trained on."
        )
        st.markdown(f"**Walk-forward**: each month of Jan–Jun 2018 predicted from all earlier "
                    f"months ({metrics['rows_walk_forward']} product-months).")
        st.markdown(metrics_table(metrics["walk_forward"]))
        st.markdown(f"**Holdout**: {metrics['holdout_start']} onwards "
                    f"({metrics['rows_holdout']} product-months; small, so noisy).")
        st.markdown(metrics_table(metrics["holdout"]))
        st.markdown(
            f"About {metrics['walk_forward_zero_change_share']:.0%} of months have no price change, "
            "so 'keep last month's price' is a strong baseline. The model estimates the chance of "
            "a change and its likely size, and multiplies them. Treat the recommendation as a "
            "signal, not a decision."
        )

