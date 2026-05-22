"""
Model evaluation module with threshold checking for CI gates.

Evaluates trained models against quality thresholds and produces
evaluation reports used by CI/CD pipelines to gate deployment.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from utils import PROCESSED_DIR, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Quality thresholds tuned for Video Game Sales dataset
# (total_sales mean ~0.35 million, median ~0.12 million)
QUALITY_THRESHOLDS = {
    "r2": 0.20,          # R-squared must be >= 0.20
    "rmse": 0.50,        # RMSE must be <= 0.50 (millions)
    "mae": 0.35,         # MAE must be <= 0.35 (millions)
}


def load_model_and_data() -> tuple:
    """Load the trained model and test data."""
    model_path = MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = joblib.load(model_path)

    test_path = PROCESSED_DIR / "test.parquet"
    test_df = pd.read_parquet(test_path)
    y_test = test_df["target"].values
    X_test = test_df.drop(columns=["target"])

    return model, X_test, y_test


def evaluate_model(model, X_test: pd.DataFrame,
                   y_test: np.ndarray) -> dict:
    """Evaluate model and compute comprehensive metrics."""
    y_pred = model.predict(X_test)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
        "mape": float(np.mean(np.abs((y_test - y_pred) / (y_test + 1e-6))) * 100),
        "mean_actual": float(np.mean(y_test)),
        "mean_predicted": float(np.mean(y_pred)),
        "median_actual": float(np.median(y_test)),
        "median_predicted": float(np.median(y_pred)),
        "num_test_samples": int(len(y_test)),
    }

    return metrics, y_pred


def check_quality_gates(metrics: dict) -> dict:
    """Check if model meets minimum quality thresholds."""
    gates = {
        "r2_pass": metrics["r2"] >= QUALITY_THRESHOLDS["r2"],
        "rmse_pass": metrics["rmse"] <= QUALITY_THRESHOLDS["rmse"],
        "mae_pass": metrics["mae"] <= QUALITY_THRESHOLDS["mae"],
    }
    gates["overall_pass"] = all(gates.values())
    gates["thresholds"] = QUALITY_THRESHOLDS
    return gates


def run_evaluation() -> dict:
    """Run the full evaluation pipeline."""
    model, X_test, y_test = load_model_and_data()

    metrics, predictions = evaluate_model(model, X_test, y_test)
    gates = check_quality_gates(metrics)

    result = {
        "metrics": metrics,
        "quality_gates": gates,
        "deployable": gates["overall_pass"],
    }

    # Save evaluation report
    report_path = MODELS_DIR / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Evaluation complete. Deployable: {gates['overall_pass']}")
    logger.info(f"Metrics: R2={metrics['r2']:.4f}, RMSE={metrics['rmse']:.4f}")

    return result


if __name__ == "__main__":
    result = run_evaluation()
    if not result["deployable"]:
        logger.error("Model failed quality gates - not suitable for deployment")
        exit(1)
    else:
        logger.info("Model passed quality gates - ready for deployment")
