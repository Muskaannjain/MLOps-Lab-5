"""Checks every prediction request before it reaches the model.

Hard errors (request rejected with status 400):
- the body is not a JSON object
- a measurement is missing, or an unknown field is sent
- a value is not a number (text, true/false, null, lists)
- a value is NaN, infinite or too large to be a number
- a value is negative, or more than 3 times the largest value seen in training

Warnings (prediction still returned):
- a value is outside the range seen in training, so the prediction is less reliable
"""

import math

from src.config import FEATURE_LABELS, FEATURES, HARD_LIMIT_FACTOR


class InputError(ValueError):
    """Raised with the full list of problems in a request."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def validate_features(payload, feature_stats: dict) -> tuple[list[float], list[str]]:
    """Return the values in model order plus any warnings, or raise InputError."""
    if not isinstance(payload, dict):
        raise InputError(["request body must be a JSON object with one field per measurement"])

    errors = []
    missing = [f for f in FEATURES if f not in payload]
    unknown = sorted(k for k in payload if k not in FEATURES)
    if missing:
        errors.append(f"missing fields: {', '.join(missing)}")
    if unknown:
        errors.append(f"unknown fields: {', '.join(map(str, unknown))}")

    values, warnings = [], []
    for feature in FEATURES:
        if feature not in payload:
            continue
        raw = payload[feature]
        # bool is a subclass of int in Python, so it must be rejected first.
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            errors.append(f"{feature} must be a number, got {type(raw).__name__}")
            continue
        try:
            value = float(raw)
        except OverflowError:
            errors.append(f"{feature} is too large")
            continue
        if not math.isfinite(value):
            errors.append(f"{feature} must be a real number, got {raw}")
            continue
        if value < 0:
            errors.append(f"{feature} cannot be negative, got {value}")
            continue

        stats = feature_stats[feature]
        hard_limit = stats["max"] * HARD_LIMIT_FACTOR
        if value > hard_limit:
            errors.append(
                f"{feature} = {value} is not a realistic value "
                f"(the largest value in training was {stats['max']})"
            )
            continue
        if value < stats["min"] or value > stats["max"]:
            warnings.append(
                f"{FEATURE_LABELS[feature]} = {value} is outside the training range "
                f"{stats['min']} to {stats['max']}, so the prediction is less reliable"
            )
        values.append(value)

    if errors:
        raise InputError(errors)
    return values, warnings
