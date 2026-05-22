"""
Unit tests for model training and evaluation.
"""
import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train import compute_metrics, train_model
from evaluate import check_quality_gates


def make_synthetic_data(n=200, n_features=10):
    X, y = make_regression(n_samples=n, n_features=n_features,
                           noise=10, random_state=42)
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(n_features)])
    return X, y


class TestComputeMetrics:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        metrics = compute_metrics(y, y)
        assert metrics["rmse"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["r2"] == pytest.approx(1.0, abs=1e-6)

    def test_known_values(self):
        y_true = np.array([3.0, -0.5, 2.0, 7.0])
        y_pred = np.array([2.5, 0.0, 2.0, 8.0])
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["rmse"] > 0
        assert metrics["mae"] > 0

    def test_returns_floats(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 2.9])
        metrics = compute_metrics(y_true, y_pred)
        assert all(isinstance(v, float) for v in metrics.values())


class TestTrainModel:
    def test_trains_and_predicts(self):
        X, y = make_synthetic_data(100, 5)
        model = train_model(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)
        assert isinstance(model, LGBMRegressor)

    def test_model_improves_over_baseline(self):
        X, y = make_synthetic_data(200, 10)
        split = int(0.8 * len(y))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y[:split], y[split:]
        model = train_model(X_train, y_train)
        preds = model.predict(X_test)
        metrics = compute_metrics(y_test, preds)
        assert metrics["r2"] > 0.3


class TestQualityGates:
    def test_all_pass(self):
        metrics = {"r2": 0.50, "rmse": 0.30, "mae": 0.20}
        gates = check_quality_gates(metrics)
        assert gates["overall_pass"] is True

    def test_r2_fails(self):
        metrics = {"r2": 0.10, "rmse": 0.20, "mae": 0.10}
        gates = check_quality_gates(metrics)
        assert gates["overall_pass"] is False

    def test_rmse_fails(self):
        metrics = {"r2": 0.80, "rmse": 1.0, "mae": 0.10}
        gates = check_quality_gates(metrics)
        assert gates["overall_pass"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
