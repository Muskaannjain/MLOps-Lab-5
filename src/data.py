"""Loads the wine dataset and checks it before training."""

import numpy as np
from sklearn.datasets import load_wine

from src.config import CLASS_NAMES, FEATURES, MIN_ROWS_PER_CLASS


class DataValidationError(ValueError):
    """Raised when the training data is not safe to train on."""


def validate_dataset(X, y) -> tuple[np.ndarray, np.ndarray]:
    """Check the data and return it as clean numpy arrays.

    Collects every problem it finds and raises one error listing all of them,
    so a bad dataset never reaches training.
    """
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise DataValidationError("features contain values that are not numbers") from None
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[1] != len(FEATURES):
        raise DataValidationError(
            f"expected {len(FEATURES)} feature columns, got shape {X.shape}"
        )
    if len(X) != len(y):
        raise DataValidationError(f"{len(X)} feature rows but {len(y)} labels")

    errors = []

    bad_values = int((~np.isfinite(X)).sum())
    if bad_values:
        errors.append(f"{bad_values} missing or infinite feature values")

    negatives = int((np.nan_to_num(X, nan=0.0) < 0).sum())
    if negatives:
        errors.append(f"{negatives} negative feature values (all measurements must be 0 or more)")

    allowed = set(range(len(CLASS_NAMES)))
    try:
        labels = {int(v) for v in y}
        not_whole = any(float(v) != int(v) for v in y)
    except (TypeError, ValueError):
        labels, not_whole = set(), True
    if not_whole or not labels <= allowed:
        errors.append(f"labels must be one of {sorted(allowed)}")
    else:
        counts = np.bincount(y.astype(int), minlength=len(CLASS_NAMES))
        for cls, count in enumerate(counts):
            if count < MIN_ROWS_PER_CLASS:
                errors.append(
                    f"{CLASS_NAMES[cls]} has {count} rows, needs at least {MIN_ROWS_PER_CLASS}"
                )

    if errors:
        raise DataValidationError("; ".join(errors))

    return X, y.astype(int)


def remove_duplicates(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop repeated rows so the same wine cannot be in both train and test.

    If the same measurements appear with different labels, the data is
    contradictory and training stops.
    """
    seen = {}
    keep = []
    for i, row in enumerate(X):
        key = row.tobytes()
        if key in seen:
            if y[seen[key]] != y[i]:
                raise DataValidationError(
                    f"rows {seen[key]} and {i} have the same measurements but different labels"
                )
            continue
        seen[key] = i
        keep.append(i)
    removed = len(X) - len(keep)
    return X[keep], y[keep], removed


def load_dataset() -> tuple[np.ndarray, np.ndarray, int]:
    """Load the built-in wine dataset, check it and remove duplicates."""
    wine = load_wine()
    X, y = validate_dataset(wine.data, wine.target)
    return remove_duplicates(X, y)
