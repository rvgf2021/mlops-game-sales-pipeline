"""
Flask API for Video Game Sales Prediction.

Provides endpoints for:
- Health check
- Model information
- Sales prediction based on game features
"""
import logging
import sys
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS

# Add project root to path for imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from model_loader import load_model, load_feature_names, load_encoders, prepare_input, get_model_info

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Load model at startup
model = None
feature_names = []
encoders = {}


def init_model():
    """Initialize model and related artifacts."""
    global model, feature_names, encoders
    try:
        model = load_model()
        feature_names = load_feature_names()
        encoders = load_encoders()
        logger.info(f"Model loaded with {len(feature_names)} features")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    status = "healthy" if model is not None else "unhealthy"
    code = 200 if model is not None else 503
    return jsonify({
        "status": status,
        "model_loaded": model is not None,
        "features": len(feature_names),
    }), code


@app.route("/model/info", methods=["GET"])
def model_info():
    """Return model metadata and metrics."""
    try:
        info = get_model_info()
        return jsonify(info), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """Make a sales prediction from game features."""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data provided"}), 400

        # Validate required fields
        required = ["console", "genre", "release_year"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing required fields: {missing}"}), 400

        # Prepare input
        X = prepare_input(data, feature_names, encoders)

        # Predict
        prediction = model.predict(X)[0]
        prediction = max(0.0, float(prediction))

        return jsonify({
            "predicted_total_sales_millions": round(prediction, 4),
            "input": {k: v for k, v in data.items()},
        }), 200

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Make batch predictions."""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    try:
        data = request.get_json()
        if not data or "games" not in data:
            return jsonify({"error": "Provide {'games': [...]}"}), 400

        games = data["games"]
        results = []
        for game in games:
            X = prepare_input(game, feature_names, encoders)
            pred = max(0.0, float(model.predict(X)[0]))
            results.append({
                "input": game,
                "predicted_sales_millions": round(pred, 4),
            })

        return jsonify({
            "predictions": results,
            "count": len(results),
        }), 200

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/", methods=["GET"])
def index():
    """Root endpoint with API documentation."""
    return jsonify({
        "service": "Video Game Sales Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "GET /health": "Health check",
            "GET /model/info": "Model metadata and metrics",
            "POST /predict": "Single prediction (requires console, genre, release_year)",
            "POST /predict/batch": "Batch predictions",
        },
        "example_input": {
            "console": "PS4",
            "genre": "Action",
            "release_year": 2020,
            "critic_score": 8.5,
            "publisher": "Sony",
            "developer": "Naughty Dog",
        },
    }), 200


# Initialize model on startup
init_model()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
