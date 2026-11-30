"""Tests for the training service, the quality gate and the settings."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import config
from src.config import SettingsError, TrainingSettings
from src.train import QualityGateError, main, run_training


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_training_saves_all_files(self):
        metrics = run_training(TrainingSettings(), self.out)
        for name in (config.MODEL_FILE, config.METRICS_FILE, config.SAMPLES_FILE):
            self.assertTrue((self.out / name).exists(), name)
        self.assertEqual(set(metrics["model_comparison"]),
                         {"logistic_regression", "svm_rbf", "random_forest"})
        self.assertGreaterEqual(metrics["test_accuracy"], 0.9)
        self.assertEqual(metrics["rows"]["train"] + metrics["rows"]["test"], 178)
        samples = json.loads((self.out / config.SAMPLES_FILE).read_text())
        self.assertEqual(len(samples), metrics["rows"]["test"])

    def test_no_temporary_files_left_behind(self):
        run_training(TrainingSettings(), self.out)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         sorted([config.MODEL_FILE, config.METRICS_FILE, config.SAMPLES_FILE]))

    def test_same_seed_gives_same_result(self):
        a = run_training(TrainingSettings(random_state=7), self.out)
        b = run_training(TrainingSettings(random_state=7), self.out)
        self.assertEqual(a["model_comparison"], b["model_comparison"])
        self.assertEqual(a["confusion_matrix"], b["confusion_matrix"])

    def test_quality_gate_blocks_weak_model(self):
        with self.assertRaisesRegex(QualityGateError, "below the minimum"):
            run_training(TrainingSettings(min_test_accuracy=1.01), self.out)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_failed_gate_keeps_previous_model(self):
        run_training(TrainingSettings(), self.out)
        before = (self.out / config.METRICS_FILE).read_text()
        with self.assertRaises(QualityGateError):
            run_training(TrainingSettings(min_test_accuracy=1.01), self.out)
        self.assertEqual((self.out / config.METRICS_FILE).read_text(), before)

    def test_main_exit_codes(self):
        with mock.patch.dict(os.environ, {"ARTIFACTS_DIR": self.tmp.name}):
            self.assertEqual(main(), 0)
        with mock.patch.dict(os.environ, {"ARTIFACTS_DIR": self.tmp.name,
                                          "MIN_TEST_ACCURACY": "1.0", "RANDOM_STATE": "42"}):
            self.assertEqual(main(), 1)  # 0.9722 < 1.0
        with mock.patch.dict(os.environ, {"ARTIFACTS_DIR": self.tmp.name, "TEST_SIZE": "abc"}):
            self.assertEqual(main(), 1)


class SettingsTests(unittest.TestCase):
    def read(self, **env):
        with mock.patch.dict(os.environ, env):
            return TrainingSettings.from_env()

    def test_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(TrainingSettings.from_env(), TrainingSettings())

    def test_valid_values_read(self):
        s = self.read(TEST_SIZE="0.3", RANDOM_STATE="1", CV_FOLDS="3", MIN_TEST_ACCURACY="0.8")
        self.assertEqual((s.test_size, s.random_state, s.cv_folds, s.min_test_accuracy),
                         (0.3, 1, 3, 0.8))

    def test_empty_value_uses_default(self):
        self.assertEqual(self.read(TEST_SIZE="  ").test_size, 0.2)

    def test_bad_values_rejected(self):
        bad = [{"TEST_SIZE": "abc"}, {"TEST_SIZE": "0.9"}, {"MIN_TEST_ACCURACY": "2"},
               {"CV_FOLDS": "1"}, {"CV_FOLDS": "2.5"}, {"RANDOM_STATE": "-1"}]
        for env in bad:
            with self.subTest(env=env), self.assertRaises(SettingsError):
                self.read(**env)


if __name__ == "__main__":
    unittest.main()
