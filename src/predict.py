"""Inference + SHAP explanation for the dashboard."""
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from src.features import FEATURE_COLUMNS, preprocess_inference_data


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


def input_warnings(bundle: dict, row) -> list[str]:
    """Flags inputs outside what the model saw in training (trees can't extrapolate)."""
    notes = []
    lo, hi = bundle["months_since_start_range"]
    if not lo <= row["months_since_start"].iloc[0] <= hi:
        notes.append("The selected month is outside the training period (Feb 2017 – Aug 2018); "
                     "the trend feature is held at its last learned value.")
    lo, hi = bundle["lag_unit_price_range"]
    if not lo <= row["lag_unit_price"].iloc[0] <= hi:
        notes.append(f"Last month's price is outside the training range (${lo:,.2f} – ${hi:,.2f}).")
    return notes


def make_prediction(bundle: dict, user_input_dict: dict):
    """
    Returns:
        tuple: (recommended_price, predicted_price_change, shap_explanation,
                model_row, warnings, change_probability)
    """
    row = preprocess_inference_data(user_input_dict)
    model = bundle["model"]
    predicted_change = float(model.predict(row)[0])
    recommended_price = float(user_input_dict["lag_unit_price"]) + predicted_change
    explanation = bundle["explainer"](row)[0]
    change_probability = float(model.change_probability(row)[0])
    return (recommended_price, predicted_change, explanation, row,
            input_warnings(bundle, row), change_probability)
