"""Tests for the training data checks."""

import unittest

import numpy as np
from sklearn.datasets import load_wine

from src.data import DataValidationError, load_dataset, remove_duplicates, validate_dataset


class DataCheckTests(unittest.TestCase):
    def setUp(self):
        wine = load_wine()
        self.X = wine.data.copy()
        self.y = wine.target.copy()

    def test_real_dataset_passes(self):
        X, y, removed = load_dataset()
        self.assertEqual(X.shape, (178, 13))
        self.assertEqual(removed, 0)

    def test_missing_value_rejected(self):
        self.X[0, 0] = np.nan
        with self.assertRaisesRegex(DataValidationError, "missing or infinite"):
            validate_dataset(self.X, self.y)

    def test_infinite_value_rejected(self):
        self.X[3, 2] = np.inf
        with self.assertRaisesRegex(DataValidationError, "missing or infinite"):
            validate_dataset(self.X, self.y)

    def test_negative_value_rejected(self):
        self.X[5, 4] = -1
        with self.assertRaisesRegex(DataValidationError, "negative"):
            validate_dataset(self.X, self.y)

    def test_text_value_rejected(self):
        X = self.X.astype(object)
        X[0, 0] = "abc"
        with self.assertRaisesRegex(DataValidationError, "not numbers"):
            validate_dataset(X, self.y)

    def test_wrong_number_of_columns_rejected(self):
        with self.assertRaisesRegex(DataValidationError, "feature columns"):
            validate_dataset(self.X[:, :10], self.y)

    def test_row_label_count_mismatch_rejected(self):
        with self.assertRaisesRegex(DataValidationError, "labels"):
            validate_dataset(self.X, self.y[:-1])

    def test_unknown_label_rejected(self):
        self.y[0] = 7
        with self.assertRaisesRegex(DataValidationError, "labels must be one of"):
            validate_dataset(self.X, self.y)

    def test_non_whole_label_rejected(self):
        y = self.y.astype(float)
        y[0] = 1.5
        with self.assertRaisesRegex(DataValidationError, "labels must be one of"):
            validate_dataset(self.X, y)

    def test_too_few_rows_in_a_class_rejected(self):
        keep = np.concatenate([np.where(self.y != 2)[0], np.where(self.y == 2)[0][:5]])
        with self.assertRaisesRegex(DataValidationError, "Cultivar 3 has 5 rows"):
            validate_dataset(self.X[keep], self.y[keep])

    def test_all_problems_reported_together(self):
        self.X[0, 0] = np.nan
        self.X[1, 1] = -2
        with self.assertRaises(DataValidationError) as ctx:
            validate_dataset(self.X, self.y)
        self.assertIn("missing", str(ctx.exception))
        self.assertIn("negative", str(ctx.exception))

    def test_duplicates_removed(self):
        X = np.vstack([self.X, self.X[:3]])
        y = np.concatenate([self.y, self.y[:3]])
        X2, y2, removed = remove_duplicates(X, y)
        self.assertEqual(removed, 3)
        self.assertEqual(len(X2), 178)
        self.assertEqual(len(y2), 178)

    def test_conflicting_duplicates_rejected(self):
        X = np.vstack([self.X, self.X[:1]])
        y = np.concatenate([self.y, [(self.y[0] + 1) % 3]])
        with self.assertRaisesRegex(DataValidationError, "different labels"):
            remove_duplicates(X, y)


if __name__ == "__main__":
    unittest.main()
