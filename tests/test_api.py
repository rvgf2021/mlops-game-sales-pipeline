"""
Unit tests for the Flask prediction API.
"""
import sys
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))


@pytest.fixture
def client():
    with patch("app.model") as mock_model, \
         patch("app.feature_names", ["console", "genre", "publisher",
                                     "developer", "critic_score",
                                     "release_year", "game_age",
                                     "release_decade", "score_bucket",
                                     "is_modern"]), \
         patch("app.encoders", {}):

        mock_model.predict = MagicMock(return_value=np.array([1.25]))
        from app import app as flask_app
        flask_app.config["TESTING"] = True
        with flask_app.test_client() as client:
            yield client


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_json(self, client):
        response = client.get("/health")
        data = response.get_json()
        assert "status" in data


class TestPredictEndpoint:
    def test_predict_with_valid_input(self, client):
        payload = {
            "console": "PS4",
            "genre": "Action",
            "release_year": 2020,
            "critic_score": 8.5,
            "publisher": "Sony",
            "developer": "Naughty Dog",
        }
        response = client.post("/predict",
                               data=json.dumps(payload),
                               content_type="application/json")
        assert response.status_code == 200
        data = response.get_json()
        assert "predicted_total_sales_millions" in data
        assert data["predicted_total_sales_millions"] >= 0

    def test_predict_missing_required_field(self, client):
        payload = {"genre": "Action", "release_year": 2020}
        response = client.post("/predict",
                               data=json.dumps(payload),
                               content_type="application/json")
        assert response.status_code == 400

    def test_predict_no_body(self, client):
        response = client.post("/predict", data=None,
                               content_type="application/json")
        assert response.status_code in (400, 415)

    def test_predict_non_json(self, client):
        response = client.post("/predict", data="not json",
                               content_type="text/plain")
        assert response.status_code in (400, 415)


class TestBatchPredictEndpoint:
    def test_batch_predict(self, client):
        payload = {
            "games": [
                {"console": "PS4", "genre": "Action", "release_year": 2020},
                {"console": "X360", "genre": "RPG", "release_year": 2015},
            ]
        }
        response = client.post("/predict/batch",
                               data=json.dumps(payload),
                               content_type="application/json")
        assert response.status_code == 200
        data = response.get_json()
        assert "predictions" in data
        assert len(data["predictions"]) == 2

    def test_batch_missing_games_key(self, client):
        payload = {"wrong_key": []}
        response = client.post("/predict/batch",
                               data=json.dumps(payload),
                               content_type="application/json")
        assert response.status_code == 400


class TestRootEndpoint:
    def test_root_returns_api_info(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.get_json()
        assert "service" in data
        assert "endpoints" in data


class TestModelInfoEndpoint:
    def test_model_info(self, client):
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.get_json()
        assert "status" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
