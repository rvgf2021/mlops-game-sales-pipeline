"""
Model loading utilities for the Flask application.
Handles loading the trained model and encoders for inference.
"""
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def load_model():
    """Load the trained model from disk."""
    model_path = MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    return joblib.load(model_path)


def load_feature_names() -> list:
    """Load feature names expected by the model."""
    feature_path = PROCESSED_DIR / "feature_names.txt"
    if not feature_path.exists():
        meta_path = MODELS_DIR / "training_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                return json.load(f).get("feature_names", [])
        return []
    with open(feature_path) as f:
        return f.read().strip().split("\n")


def load_encoders():
    """Load categorical encoders."""
    encoders_path = PROCESSED_DIR / "encoders.joblib"
    if encoders_path.exists():
        return joblib.load(encoders_path)
    return {}


def prepare_input(data: dict, feature_names: list, encoders: dict) -> pd.DataFrame:
    """Convert API input JSON to model-ready DataFrame."""
    row = {}
    release_year = data.get("release_year", 2010)
    critic_score = data.get("critic_score", 7.0)

    for feat in feature_names:
        if feat in data:
            row[feat] = data[feat]
        elif feat == "game_age":
            row[feat] = 2020 - release_year
        elif feat == "release_decade":
            row[feat] = int(release_year / 10) * 10
        elif feat == "score_bucket":
            if critic_score < 5:
                row[feat] = "poor"
            elif critic_score < 7:
                row[feat] = "average"
            elif critic_score < 8:
                row[feat] = "good"
            elif critic_score < 9:
                row[feat] = "great"
            else:
                row[feat] = "excellent"
        elif feat == "is_modern":
            row[feat] = 1 if release_year >= 2005 else 0
        else:
            row[feat] = 0

    df = pd.DataFrame([row])

    # Encode categoricals
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: le.transform([str(x)])[0]
                if str(x) in le.classes_ else -1
            )

    # Ensure numeric
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Reorder to match feature_names
    df = df[[c for c in feature_names if c in df.columns]]

    return df


def get_model_info() -> dict:
    """Get model metadata for the info endpoint."""
    meta_path = MODELS_DIR / "training_metadata.json"
    metrics_path = MODELS_DIR / "metrics.json"
    info = {"status": "loaded"}

    if meta_path.exists():
        with open(meta_path) as f:
            info["metadata"] = json.load(f)
    if metrics_path.exists():
        with open(metrics_path) as f:
            info["metrics"] = json.load(f)

    return info
