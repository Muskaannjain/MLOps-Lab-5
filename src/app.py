"""Serving app: a dashboard page plus a JSON API for the trained model.

Routes
  GET  /                 dashboard page
  GET  /health           used by the Docker health check
  GET  /api/model-info   which model is served and how it scored
  GET  /api/sample       a random wine from the test set (to fill the form)
  POST /api/predict      predict the cultivar from 13 measurements

In Docker it runs with gunicorn:  gunicorn "src.app:create_app()"
Locally for a quick check:        python -m src.app
"""

import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import sklearn
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from src import config
from src.config import CLASS_NAMES, FEATURE_LABELS, FEATURES
from src.validation import InputError, validate_features

MAX_REQUEST_BYTES = 16 * 1024


class ArtifactError(RuntimeError):
    """Raised when the model files are missing or do not match this app."""


def load_artifacts(folder: Path):
    metrics_path = folder / config.METRICS_FILE
    model_path = folder / config.MODEL_FILE
    samples_path = folder / config.SAMPLES_FILE

    missing = [p.name for p in (metrics_path, model_path, samples_path) if not p.exists()]
    if missing:
        raise ArtifactError(
            f"model files not found in {folder}: {', '.join(missing)}. "
            "Run the training service first (docker compose up runs it automatically)."
        )

    try:
        metrics = json.loads(metrics_path.read_text())
        samples = json.loads(samples_path.read_text())
        model = joblib.load(model_path)
    except Exception as err:  # corrupt or unreadable files
        raise ArtifactError(f"could not read the model files in {folder}: {err}") from err

    if metrics.get("features") != FEATURES:
        raise ArtifactError("the saved model was trained on different features than this app expects")
    if metrics.get("sklearn_version") != sklearn.__version__:
        raise ArtifactError(
            f"model was trained with scikit-learn {metrics.get('sklearn_version')} "
            f"but this app runs {sklearn.__version__}; retrain the model"
        )
    if not samples:
        raise ArtifactError("samples.json is empty")
    return model, metrics, samples


def create_app(artifacts_dir=None) -> Flask:
    folder = Path(artifacts_dir) if artifacts_dir else config.artifacts_dir()
    model, metrics, samples = load_artifacts(folder)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    app.json.sort_keys = False

    def error(status: int, message: str, details=None):
        body = {"error": message}
        if details:
            body["details"] = details
        return jsonify(body), status

    @app.errorhandler(HTTPException)
    def handle_http_error(err):
        # 404, 405, 413 and others come back as JSON instead of an HTML page.
        return error(err.code, err.name)

    @app.errorhandler(Exception)
    def handle_unexpected(err):
        app.logger.exception("unexpected error")
        return error(500, "internal server error")

    @app.get("/")
    def dashboard():
        return render_template(
            "index.html",
            features=FEATURES,
            labels=FEATURE_LABELS,
            stats=metrics["feature_stats"],
        )

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": metrics["model_name"],
                        "trained_at": metrics["trained_at"]})

    @app.get("/api/model-info")
    def model_info():
        return jsonify(metrics)

    @app.get("/api/sample")
    def sample():
        return jsonify(random.choice(samples))

    @app.post("/api/predict")
    def predict():
        if not request.is_json:
            return error(415, "Content-Type must be application/json")
        payload = request.get_json(silent=True)
        if payload is None:
            return error(400, "request body must be a valid JSON object")
        try:
            values, warnings = validate_features(payload, metrics["feature_stats"])
        except InputError as err:
            return error(400, "invalid input", err.errors)

        probabilities = model.predict_proba(np.array([values]))[0]
        by_class = {CLASS_NAMES[int(c)]: round(float(p), 4)
                    for c, p in zip(model.classes_, probabilities)}
        predicted = max(by_class, key=by_class.get)
        return jsonify({
            "predicted_class": predicted,
            "confidence": by_class[predicted],
            "probabilities": by_class,
            "warnings": warnings,
            "model": metrics["model_name"],
        })

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
