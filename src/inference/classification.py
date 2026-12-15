"""Cancellation prediction from the saved classification pipelines.

Nothing here trains a model. Saved artifacts (created by
`python -m src.classification.final_model`):
    artifacts/classification/<model>.joblib   fitted preprocessing + model
    artifacts/classification/metadata.json    selected model, thresholds, ...

A booking is a dict of source columns. The same booking dict as the ADR
prediction can be passed: columns the classifier does not use (Country,
DepositType) are simply ignored.
"""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.inference.regression import EXAMPLE_BOOKING, booking_from_form  # noqa: F401
from src.preprocessing.classification import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_FEATURES,
    to_classification_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"


class ArtifactsMissingError(FileNotFoundError):
    """Raised when the classification models have not been saved yet."""


def artifacts_available():
    return (ARTIFACT_DIR / "metadata.json").exists()


@lru_cache(maxsize=1)
def load_metadata():
    path = ARTIFACT_DIR / "metadata.json"
    if not path.exists():
        raise ArtifactsMissingError(
            "No saved classification models found. Run "
            "'python -m src.classification.final_model' first."
        )
    with open(path) as file:
        return json.load(file)


@lru_cache(maxsize=None)
def load_model(name=None):
    name = name or load_metadata()["selected_model"]
    path = ARTIFACT_DIR / f"{name}.joblib"
    if not path.exists():
        raise ArtifactsMissingError(f"Missing artifact: {path}")
    return joblib.load(path)


def clear_cache():
    load_metadata.cache_clear()
    load_model.cache_clear()


def _as_frame(booking):
    missing = [c for c in CLASSIFICATION_FEATURES if c not in booking]
    if missing:
        raise ValueError(f"Booking is missing fields: {missing}")
    return to_classification_inputs(pd.DataFrame([booking]))


def predict_cancellation(booking, model_name=None):
    """Probability of cancellation and the yes/no decision for one booking.

    The decision uses the model's threshold chosen on the validation split.
    """
    metadata = load_metadata()
    name = model_name or metadata["selected_model"]
    probability = float(load_model(name).predict_proba(_as_frame(booking))[0, 1])
    threshold = float(metadata["decision_thresholds"][name])
    return {
        "model": name,
        "probability": probability,
        "threshold": threshold,
        "will_cancel": probability >= threshold,
    }


def predict_cancellation_all(booking):
    """Predictions of every saved finalist, deployed model first."""
    metadata = load_metadata()
    order = [metadata["selected_model"]] + [
        n for n in metadata["finalists"] if n != metadata["selected_model"]
    ]
    return [predict_cancellation(booking, name) for name in order]


def category_options():
    """Categories the deployed model learned, per categorical column."""
    encoder = (
        load_model().named_steps["preprocessor"]
        .named_steps["columns"].named_transformers_["cat"]
    )
    return {
        column: sorted(str(v) for v in values)
        for column, values in zip(CLASSIFICATION_CATEGORICAL_FEATURES, encoder.categories_)
    }


def main():
    """Command-line check: predict the example booking with every finalist."""
    selected = load_metadata()["selected_model"]
    for result in predict_cancellation_all(EXAMPLE_BOOKING):
        decision = "WILL CANCEL" if result["will_cancel"] else "will stay"
        marker = "  <- deployed" if result["model"] == selected else ""
        print(f"{result['model']:<15} P(cancel) = {result['probability']:.3f} "
              f"(threshold {result['threshold']:.2f}) -> {decision}{marker}")


if __name__ == "__main__":
    main()
