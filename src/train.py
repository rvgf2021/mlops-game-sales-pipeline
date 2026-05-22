"""
Model training pipeline for Video Game Sales prediction.

Trains a LightGBM regression model and saves the model
along with training metadata.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from lightgbm import LGBMRegressor

from utils import ensure_dirs, save_metadata, PROCESSED_DIR, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


DEFAULT_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 10,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def load_processed_data() -> tuple:
    """Load processed train and test data."""
    train_path = PROCESSED_DIR / "train.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed data not found. Run preprocess.py first."
        )

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    y_train = train_df["target"].values
    X_train = train_df.drop(columns=["target"])

    y_test = test_df["target"].values
    X_test = test_df.drop(columns=["target"])

    return X_train, X_test, y_train, y_test


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100),
    }


def train_model(X_train: pd.DataFrame, y_train: np.ndarray,
                params: dict = None) -> LGBMRegressor:
    """Train the regression model."""
    if params is None:
        params = DEFAULT_PARAMS.copy()

    logger.info(f"Training model with params: {params}")

    model = LGBMRegressor(**params)
    model.fit(X_train, y_train)

    logger.info("Model training complete")
    return model


def save_model(model: LGBMRegressor, metrics: dict, metadata: dict) -> str:
    """Save model, metrics, and metadata."""
    ensure_dirs()

    # Save model
    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(model, model_path)

    # Save metrics
    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save training metadata
    meta_path = MODELS_DIR / "training_metadata.json"
    save_metadata(metadata, str(meta_path))

    logger.info(f"Model saved to {model_path}")
    return str(model_path)


def run_training(model_params: dict = None, save: bool = True) -> dict:
    """Run the full training pipeline."""
    ensure_dirs()

    # Load data
    X_train, X_test, y_train, y_test = load_processed_data()

    # Load feature names
    feature_names_path = PROCESSED_DIR / "feature_names.txt"
    with open(feature_names_path) as f:
        feature_names = f.read().strip().split("\n")

    # Train
    model = train_model(X_train, y_train, model_params)

    # Evaluate on test set
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    logger.info(f"Test metrics: {metrics}")

    # Feature importance
    importance = dict(
        zip(feature_names, model.feature_importances_.tolist())
    )
    importance = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
    )

    metadata = {
        "model_type": "LGBMRegressor",
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_importance": importance,
        "model_params": {k: str(v) for k, v in model.get_params().items()},
    }

    if save:
        save_model(model, metrics, metadata)

    return {
        "metrics": metrics,
        "metadata": metadata,
    }


if __name__ == "__main__":
    result = run_training()
    logger.info(f"Final metrics: {result['metrics']}")
