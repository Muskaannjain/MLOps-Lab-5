"""Tests for the serving app, using Flask's test client (no server needed)."""

import json
import tempfile
import unittest
from pathlib import Path

from src import config
from src.app import ArtifactError, create_app
from src.config import CLASS_NAMES, FEATURES, TrainingSettings
from src.train import run_training


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        run_training(TrainingSettings(), Path(cls.tmp.name))
        cls.client = create_app(cls.tmp.name).test_client()
        cls.sample = json.loads((Path(cls.tmp.name) / config.SAMPLES_FILE).read_text())[0]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def post(self, payload):
        return self.client.post("/api/predict", json=payload)

    def test_dashboard_page(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        page = res.get_data(as_text=True)
        self.assertIn("Wine Cultivar Classifier", page)
        for feature in FEATURES:
            self.assertIn(f'name="{feature}"', page)

    def test_static_files(self):
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/style.css").status_code, 200)

    def test_health(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json["status"], "ok")

    def test_model_info(self):
        res = self.client.get("/api/model-info")
        self.assertEqual(res.status_code, 200)
        self.assertIn("model_comparison", res.json)

    def test_sample(self):
        res = self.client.get("/api/sample")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(set(res.json["features"]), set(FEATURES))
        self.assertIn(res.json["true_class"], CLASS_NAMES)

    def test_valid_prediction(self):
        res = self.post(self.sample["features"])
        self.assertEqual(res.status_code, 200)
        body = res.json
        self.assertIn(body["predicted_class"], CLASS_NAMES)
        self.assertAlmostEqual(sum(body["probabilities"].values()), 1.0, places=2)
        self.assertEqual(body["confidence"], max(body["probabilities"].values()))
        self.assertEqual(body["warnings"], [])

    def test_out_of_range_value_gives_warning(self):
        payload = dict(self.sample["features"])
        payload["alcohol"] = 16.0
        res = self.post(payload)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.json["warnings"]), 1)

    def test_missing_field_is_400(self):
        payload = dict(self.sample["features"])
        del payload["hue"]
        res = self.post(payload)
        self.assertEqual(res.status_code, 400)
        self.assertIn("missing fields: hue", res.json["details"][0])

    def test_bad_values_are_400(self):
        for field, value in [("hue", "abc"), ("ash", -1), ("proline", 99999), ("ash", None)]:
            payload = dict(self.sample["features"])
            payload[field] = value
            with self.subTest(field=field, value=value):
                self.assertEqual(self.post(payload).status_code, 400)

    def test_nan_in_json_is_400(self):
        # Python's JSON reader accepts NaN, so the app must catch it itself.
        body = json.dumps(self.sample["features"]).replace(
            str(self.sample["features"]["alcohol"]), "NaN", 1)
        res = self.client.post("/api/predict", data=body, content_type="application/json")
        self.assertEqual(res.status_code, 400)
        self.assertIn("alcohol must be a real number", " ".join(res.json["details"]))

    def test_invalid_json_is_400(self):
        res = self.client.post("/api/predict", data="{not json", content_type="application/json")
        self.assertEqual(res.status_code, 400)
        self.assertIn("valid JSON", res.json["error"])

    def test_json_list_is_400(self):
        self.assertEqual(self.post([1, 2, 3]).status_code, 400)

    def test_wrong_content_type_is_415(self):
        res = self.client.post("/api/predict", data="alcohol=13", content_type="text/plain")
        self.assertEqual(res.status_code, 415)

    def test_get_on_predict_is_405_json(self):
        res = self.client.get("/api/predict")
        self.assertEqual(res.status_code, 405)
        self.assertIn("error", res.json)

    def test_unknown_route_is_404_json(self):
        res = self.client.get("/api/nothing")
        self.assertEqual(res.status_code, 404)
        self.assertIn("error", res.json)

    def test_too_large_body_is_413(self):
        body = json.dumps({"x": "a" * 20000})
        res = self.client.post("/api/predict", data=body, content_type="application/json")
        self.assertEqual(res.status_code, 413)


class ArtifactTests(unittest.TestCase):
    def test_missing_files_fail_clearly(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(ArtifactError, "Run the training service first"):
                create_app(empty)

    def test_corrupt_model_fails_clearly(self):
        with tempfile.TemporaryDirectory() as d:
            run_training(TrainingSettings(), Path(d))
            (Path(d) / config.MODEL_FILE).write_text("not a model")
            with self.assertRaisesRegex(ArtifactError, "could not read"):
                create_app(d)

    def test_version_mismatch_fails_clearly(self):
        with tempfile.TemporaryDirectory() as d:
            run_training(TrainingSettings(), Path(d))
            path = Path(d) / config.METRICS_FILE
            metrics = json.loads(path.read_text())
            metrics["sklearn_version"] = "0.0.1"
            path.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ArtifactError, "retrain the model"):
                create_app(d)


if __name__ == "__main__":
    unittest.main()
