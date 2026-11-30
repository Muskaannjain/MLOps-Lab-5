"""Tests for the prediction input checks."""

import unittest

from src.config import FEATURES
from src.validation import InputError, validate_features

STATS = {f: {"min": 1.0, "max": 10.0, "median": 5.0} for f in FEATURES}


def good_payload():
    return {f: 5.0 for f in FEATURES}


class InputValidationTests(unittest.TestCase):
    def assert_rejected(self, payload, expected_text):
        with self.assertRaises(InputError) as ctx:
            validate_features(payload, STATS)
        self.assertTrue(any(expected_text in e for e in ctx.exception.errors),
                        f"'{expected_text}' not in {ctx.exception.errors}")

    def test_valid_input_accepted_in_model_order(self):
        payload = good_payload()
        payload["alcohol"] = 2.0
        values, warnings = validate_features(payload, STATS)
        self.assertEqual(len(values), 13)
        self.assertEqual(values[0], 2.0)
        self.assertEqual(warnings, [])

    def test_whole_numbers_accepted(self):
        payload = {f: 5 for f in FEATURES}
        values, _ = validate_features(payload, STATS)
        self.assertTrue(all(isinstance(v, float) for v in values))

    def test_not_an_object_rejected(self):
        for payload in ([1, 2, 3], "text", 5, None):
            self.assert_rejected(payload, "JSON object")

    def test_missing_field_rejected(self):
        payload = good_payload()
        del payload["proline"]
        self.assert_rejected(payload, "missing fields: proline")

    def test_unknown_field_rejected(self):
        payload = good_payload()
        payload["price"] = 20
        self.assert_rejected(payload, "unknown fields: price")

    def test_text_rejected(self):
        payload = good_payload()
        payload["hue"] = "1.2"
        self.assert_rejected(payload, "hue must be a number, got str")

    def test_boolean_rejected(self):
        payload = good_payload()
        payload["ash"] = True
        self.assert_rejected(payload, "ash must be a number, got bool")

    def test_null_and_list_rejected(self):
        payload = good_payload()
        payload["ash"] = None
        payload["hue"] = [1, 2]
        self.assert_rejected(payload, "ash must be a number, got NoneType")
        self.assert_rejected(payload, "hue must be a number, got list")

    def test_nan_and_infinity_rejected(self):
        payload = good_payload()
        payload["alcohol"] = float("nan")
        payload["magnesium"] = float("inf")
        self.assert_rejected(payload, "alcohol must be a real number")
        self.assert_rejected(payload, "magnesium must be a real number")

    def test_huge_integer_rejected(self):
        payload = good_payload()
        payload["proline"] = 10 ** 400
        self.assert_rejected(payload, "proline is too large")

    def test_negative_rejected(self):
        payload = good_payload()
        payload["malic_acid"] = -0.5
        self.assert_rejected(payload, "malic_acid cannot be negative")

    def test_unrealistic_value_rejected(self):
        payload = good_payload()
        payload["alcohol"] = 31.0  # limit is 3 x 10
        self.assert_rejected(payload, "not a realistic value")

    def test_value_at_hard_limit_accepted_with_warning(self):
        payload = good_payload()
        payload["alcohol"] = 30.0
        values, warnings = validate_features(payload, STATS)
        self.assertEqual(values[0], 30.0)
        self.assertEqual(len(warnings), 1)

    def test_outside_training_range_gives_warning(self):
        payload = good_payload()
        payload["hue"] = 0.5
        payload["proline"] = 12.0
        _, warnings = validate_features(payload, STATS)
        self.assertEqual(len(warnings), 2)
        self.assertIn("outside the training range", warnings[0])

    def test_zero_accepted(self):
        payload = good_payload()
        payload["ash"] = 0
        values, warnings = validate_features(payload, STATS)
        self.assertEqual(values[2], 0.0)
        self.assertEqual(len(warnings), 1)

    def test_every_problem_reported(self):
        payload = good_payload()
        del payload["ash"]
        payload["hue"] = "x"
        payload["alcohol"] = -1
        payload["extra"] = 1
        with self.assertRaises(InputError) as ctx:
            validate_features(payload, STATS)
        self.assertEqual(len(ctx.exception.errors), 4)


if __name__ == "__main__":
    unittest.main()
