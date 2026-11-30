"""Settings shared by the training and serving containers.

Training settings can be changed with environment variables (set in
docker-compose.yml), so the model can be retrained with new settings
without editing code or rebuilding the image.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# The 13 chemical measurements in the wine dataset, in the order the model expects.
# "od280/od315_of_diluted_wines" is renamed to "od280_od315" so it is a clean JSON key.
FEATURES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315",
    "proline",
]

FEATURE_LABELS = {
    "alcohol": "Alcohol (%)",
    "malic_acid": "Malic acid (g/L)",
    "ash": "Ash (g/L)",
    "alcalinity_of_ash": "Alcalinity of ash",
    "magnesium": "Magnesium (mg/L)",
    "total_phenols": "Total phenols",
    "flavanoids": "Flavanoids",
    "nonflavanoid_phenols": "Nonflavanoid phenols",
    "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Color intensity",
    "hue": "Hue",
    "od280_od315": "OD280/OD315 ratio",
    "proline": "Proline (mg/L)",
}

# The dataset labels the three grape cultivars 0, 1 and 2.
CLASS_NAMES = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]

MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
SAMPLES_FILE = "samples.json"

# A value more than this many times the largest training value is treated as impossible.
HARD_LIMIT_FACTOR = 3.0

# Each class needs at least this many rows so the split and cross-validation work.
MIN_ROWS_PER_CLASS = 10


def artifacts_dir() -> Path:
    """Folder where the model files are saved and read.

    In Docker this is /artifacts (the shared volume). Locally it is ./artifacts.
    """
    default = Path(__file__).resolve().parent.parent / "artifacts"
    return Path(os.environ.get("ARTIFACTS_DIR", str(default)))


class SettingsError(ValueError):
    """Raised when an environment variable has a bad value."""


def _read_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a number, got '{raw}'") from None
    if not (low <= value <= high):
        raise SettingsError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _read_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a whole number, got '{raw}'") from None
    if not (low <= value <= high):
        raise SettingsError(f"{name} must be between {low} and {high}, got {value}")
    return value


@dataclass(frozen=True)
class TrainingSettings:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    min_test_accuracy: float = 0.90

    @classmethod
    def from_env(cls) -> "TrainingSettings":
        return cls(
            test_size=_read_float("TEST_SIZE", 0.2, 0.1, 0.5),
            random_state=_read_int("RANDOM_STATE", 42, 0, 2**31 - 1),
            cv_folds=_read_int("CV_FOLDS", 5, 2, 10),
            min_test_accuracy=_read_float("MIN_TEST_ACCURACY", 0.90, 0.0, 1.0),
        )
