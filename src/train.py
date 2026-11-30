"""Training service.

1. Loads and checks the wine dataset.
2. Compares three models with cross-validation on the training data only.
3. Retrains the best one and tests it once on the held-out test set.
4. Quality gate: if test accuracy is below MIN_TEST_ACCURACY, it exits with an
   error and saves nothing, so the serving container never starts.
5. Otherwise saves the model, its metrics and some test samples to the shared
   artifacts folder.

Run with:  python -m src.train
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.config import CLASS_NAMES, FEATURES, SettingsError, TrainingSettings
from src.data import DataValidationError, load_dataset


class QualityGateError(RuntimeError):
    """Raised when the trained model is not good enough to be served."""


def build_candidates(random_state: int) -> dict[str, Pipeline]:
    """The models to compare.

    The scaler is part of each pipeline, so it is saved together with the model
    and the serving app can never forget to scale the input. The random forest
    has no scaler because tree models do not need one.
    """
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, random_state=random_state)),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            # SVC does not give probabilities by itself, so it is wrapped in a calibrator.
            ("model", CalibratedClassifierCV(SVC(kernel="rbf", random_state=random_state),
                                             ensemble=False)),
        ]),
        "random_forest": Pipeline([
            ("model", RandomForestClassifier(n_estimators=300, random_state=random_state)),
        ]),
    }


def _write_atomically(path: Path, write) -> None:
    """Write to a temporary file first, then rename it into place.

    The serving container can never read a half-written file.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        write(tmp)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def run_training(settings: TrainingSettings, out_dir: Path) -> dict:
    X, y, duplicates_removed = load_dataset()
    print(f"[data] {len(X)} rows, {len(FEATURES)} features, {duplicates_removed} duplicates removed")
    print(f"[data] rows per class: {dict(zip(CLASS_NAMES, np.bincount(y).tolist()))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.test_size, random_state=settings.random_state, stratify=y
    )

    # Cross-validation folds cannot be more than the smallest class in the training set.
    folds = min(settings.cv_folds, int(np.bincount(y_train).min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=settings.random_state)

    print(f"[train] comparing models with {folds}-fold cross-validation (macro F1)")
    comparison = {}
    for name, pipeline in build_candidates(settings.random_state).items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        comparison[name] = {"cv_f1_mean": round(float(scores.mean()), 4),
                            "cv_f1_std": round(float(scores.std()), 4)}
        print(f"[train]   {name:<20} F1 {scores.mean():.4f} +/- {scores.std():.4f}")

    # Highest mean score wins; on a tie, the earlier (simpler) model in the list wins.
    best_name = max(comparison, key=lambda n: comparison[n]["cv_f1_mean"])
    print(f"[train] best model: {best_name}")

    model = build_candidates(settings.random_state)[best_name]
    model.fit(X_train, y_train)

    # The test set is used only once, here, after the model is chosen.
    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report = classification_report(
        y_test, y_pred, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0,
    )
    print(f"[test] accuracy {accuracy:.4f}, macro F1 {macro_f1:.4f}")

    if accuracy < settings.min_test_accuracy:
        raise QualityGateError(
            f"test accuracy {accuracy:.4f} is below the minimum {settings.min_test_accuracy:.4f}; "
            "the new model was not saved and will not be served"
        )
    print(f"[gate] passed (minimum accuracy {settings.min_test_accuracy:.2f})")

    feature_stats = {
        feature: {
            "min": float(X_train[:, i].min()),
            "max": float(X_train[:, i].max()),
            "median": float(np.median(X_train[:, i])),
        }
        for i, feature in enumerate(FEATURES)
    }

    metrics = {
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "sklearn_version": sklearn.__version__,
        "settings": {
            "test_size": settings.test_size,
            "random_state": settings.random_state,
            "cv_folds": folds,
            "min_test_accuracy": settings.min_test_accuracy,
        },
        "rows": {"train": int(len(X_train)), "test": int(len(X_test)),
                 "duplicates_removed": int(duplicates_removed)},
        "model_comparison": comparison,
        "test_accuracy": round(accuracy, 4),
        "test_macro_f1": round(macro_f1, 4),
        "per_class_recall": {c: round(float(report[c]["recall"]), 4) for c in CLASS_NAMES},
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
        "class_names": CLASS_NAMES,
        "features": FEATURES,
        "feature_stats": feature_stats,
    }

    samples = [
        {"features": dict(zip(FEATURES, [float(v) for v in row])),
         "true_class": CLASS_NAMES[int(label)]}
        for row, label in zip(X_test, y_test)
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomically(out_dir / config.MODEL_FILE, lambda p: joblib.dump(model, p))
    _write_atomically(out_dir / config.SAMPLES_FILE,
                      lambda p: Path(p).write_text(json.dumps(samples, indent=2)))
    # metrics.json is written last: the serving app treats it as "training finished".
    _write_atomically(out_dir / config.METRICS_FILE,
                      lambda p: Path(p).write_text(json.dumps(metrics, indent=2)))
    print(f"[save] model, metrics and {len(samples)} test samples saved to {out_dir}")
    return metrics


def main() -> int:
    print("=" * 60)
    print("  Wine Cultivar Classifier - training service")
    print("=" * 60)
    try:
        settings = TrainingSettings.from_env()
        run_training(settings, config.artifacts_dir())
    except (SettingsError, DataValidationError, QualityGateError) as err:
        print(f"[error] {err}")
        return 1
    except OSError as err:
        print(f"[error] could not save the model files: {err}")
        return 1
    print("[done] training finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
