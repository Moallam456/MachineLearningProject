"""Booking segment prediction from saved clustering pipelines.

The application calls these functions; nothing here trains a model.
Saved artifacts (created by `python -m src.clustering.kmeans_experiment` and
`python -m src.clustering.pca_analysis`):
    artifacts/clustering/clustering_model.joblib   fitted preprocessing + model
    artifacts/clustering/pca_2d.joblib             fitted preprocessing + 2D PCA
    artifacts/clustering/metadata.json             selected model, profiles, PCA info
"""

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing.clustering import (
    CATEGORICAL_FEATURES,
    CLUSTERING_FEATURES,
    to_model_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering"

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]


class ArtifactsMissingError(FileNotFoundError):
    """Raised when the clustering models have not been trained/saved yet."""


def artifacts_available():
    return (
        (ARTIFACT_DIR / "metadata.json").exists()
        and (ARTIFACT_DIR / "clustering_model.joblib").exists()
    )


@lru_cache(maxsize=1)
def load_metadata():
    path = ARTIFACT_DIR / "metadata.json"
    if not path.exists():
        raise ArtifactsMissingError(
            "No saved clustering artifacts found. Run "
            "'python -m src.clustering.kmeans_experiment' first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_model(name="clustering_model"):
    path = ARTIFACT_DIR / f"{name}.joblib"
    if not path.exists():
        raise ArtifactsMissingError(f"Missing clustering artifact: {path}")
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_pca_2d():
    path = ARTIFACT_DIR / "pca_2d.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def clear_cache():
    """Forget cached artifacts after rerunning clustering."""
    load_metadata.cache_clear()
    load_model.cache_clear()
    load_pca_2d.cache_clear()


def booking_from_form(arrival_date, **fields):
    """Build a clustering-ready booking dict from an arrival date + booking fields."""
    booking = dict(fields)
    booking["ArrivalDateMonth"] = MONTH_NAMES[arrival_date.month - 1]
    return booking


def _as_frame(booking):
    missing = [col for col in CLUSTERING_FEATURES if col not in booking]
    if missing:
        raise ValueError(f"Booking is missing clustering fields: {missing}")
    return to_model_inputs(pd.DataFrame([booking]))


def category_options():
    """Categories learned by the deployed OneHotEncoder per categorical column."""
    encoder = (
        load_model()
        .named_steps["preprocessor"]
        .named_steps["columns"]
        .named_transformers_["cat"]
    )
    return {
        column: sorted(str(value) for value in values)
        for column, values in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }


def predict_cluster(booking):
    """Predict cluster ID, business segment profile, distances, and 2D PCA coords."""
    frame = _as_frame(booking)
    pipeline = load_model()
    metadata = load_metadata()
    profiles = metadata.get("cluster_profiles", {})

    cluster_id = int(pipeline.predict(frame)[0])
    cid_str = str(cluster_id)
    profile = profiles.get(cid_str, {})

    distances = {}
    estimator = pipeline.named_steps.get("model")
    preprocessor = pipeline.named_steps.get("preprocessor")
    if estimator is not None and hasattr(estimator, "transform") and preprocessor is not None:
        X_enc = preprocessor.transform(frame)
        dists = estimator.transform(X_enc)[0]
        for idx, d in enumerate(dists):
            seg = profiles.get(str(idx), {}).get("segment_name", f"Cluster {idx}")
            distances[f"Cluster {idx} ({seg})"] = round(float(d), 3)

    pca_coords = None
    pca_pipe = load_pca_2d()
    if pca_pipe is not None:
        coords = pca_pipe.transform(frame)[0]
        pca_coords = (round(float(coords[0]), 4), round(float(coords[1]), 4))

    return {
        "cluster_id": cluster_id,
        "segment_name": profile.get("segment_name", f"Cluster {cluster_id}"),
        "segment_description": profile.get("description", ""),
        "profile": profile,
        "distances": distances,
        "pca_coords": pca_coords,
    }


EXAMPLE_BOOKING = booking_from_form(
    date(2017, 8, 10),
    LeadTime=30,
    ADR=125.0,
    StaysInWeekendNights=1,
    StaysInWeekNights=2,
    Adults=2,
    Children=0,
    Babies=0,
    IsRepeatedGuest=0,
    PreviousCancellations=0,
    PreviousBookingsNotCanceled=0,
    Meal="BB",
    MarketSegment="Online TA",
    DistributionChannel="TA/TO",
    ReservedRoomType="A",
    DepositType="No Deposit",
    CustomerType="Transient",
)


def main():
    """Command-line verification: assign the example booking using saved artifacts."""
    print("Example booking:")
    for key, value in EXAMPLE_BOOKING.items():
        print(f"  {key}: {value}")
    result = predict_cluster(EXAMPLE_BOOKING)
    print("\nPrediction (from saved artifacts):")
    print(f"  Cluster ID:   {result['cluster_id']}")
    print(f"  Segment name: {result['segment_name']}")
    if result["segment_description"]:
        print(f"  Description:  {result['segment_description']}")
    if result["pca_coords"] is not None:
        print(f"  2D PCA:       PC1={result['pca_coords'][0]}, PC2={result['pca_coords'][1]}")
    if result["distances"]:
        print("  Distances to centroids:")
        for label, dist in result["distances"].items():
            print(f"    {label}: {dist:.3f}")


if __name__ == "__main__":
    main()
