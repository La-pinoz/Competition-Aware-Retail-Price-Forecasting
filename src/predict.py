"""Inference + SHAP explanation for the dashboard."""
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from src.features import FEATURE_COLUMNS, month_label, preprocess_inference_data


@dataclass
class Prediction:
    recommended_price: float
    price_change: float  # in dollars, from last month's price
    change_probability: float
    explanation: shap.Explanation  # SHAP contributions to price_change
    features: pd.DataFrame  # the one row the model saw
    warnings: list[str]  # inputs outside the training range


def load_prediction_model(model_path: str = "model.pkl") -> dict:
    """Loads the bundle written by src/train.py and builds its SHAP explainer once."""
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"{model_path} is not a model bundle; retrain with `python -m src.train`.")
    if bundle["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("model.pkl was trained on different features; retrain with `python -m src.train`.")
    if bundle.get("sklearn_version") != sklearn.__version__:
        warnings.warn(f"model.pkl was saved with scikit-learn {bundle.get('sklearn_version')}, "
                      f"running {sklearn.__version__}. Pin versions or retrain.", stacklevel=2)

    model = bundle["model"]

    def predict_change(X):
        # SHAP passes numpy arrays; the model needs named columns
        return model.predict(pd.DataFrame(np.asarray(X), columns=FEATURE_COLUMNS))

    # The hurdle model is two forests combined non-linearly, so use SHAP's
    # model-agnostic (permutation) explainer against a background sample.
    bundle["explainer"] = shap.Explainer(
        predict_change, shap.maskers.Independent(bundle["shap_background"], max_samples=100),
        feature_names=FEATURE_COLUMNS)
    return bundle


def input_warnings(bundle: dict, row: pd.DataFrame) -> list[str]:
    """Flags inputs outside what the model saw in training (trees can't extrapolate)."""
    notes = []
    lo, hi = bundle["months_since_start_range"]
    if not lo <= row["months_since_start"].iloc[0] <= hi:
        notes.append(f"The selected month is outside the training period ({month_label(lo)} – "
                     f"{month_label(hi)}); the trend feature is held at the nearest value "
                     "seen in training.")
    lo, hi = bundle["lag_unit_price_range"]
    if not lo <= row["lag_unit_price"].iloc[0] <= hi:
        notes.append(f"Last month's price is outside the training range (${lo:,.2f} – ${hi:,.2f}).")
    return notes


def make_prediction(bundle: dict, user_input_dict: dict) -> Prediction:
    """Prices one dashboard input (keys as in preprocess_inference_data) and explains it."""
    row = preprocess_inference_data(user_input_dict)
    model = bundle["model"]
    price_change = float(model.predict(row)[0])
    return Prediction(
        recommended_price=float(user_input_dict["lag_unit_price"]) + price_change,
        price_change=price_change,
        change_probability=float(model.change_probability(row)[0]),
        explanation=bundle["explainer"](row)[0],
        features=row,
        warnings=input_warnings(bundle, row),
    )
