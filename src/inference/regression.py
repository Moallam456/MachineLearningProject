"""ADR prediction from the saved regression pipelines.

The application calls these functions; nothing here trains a model.
Saved artifacts (created by `python -m src.regression.final_model`):
    artifacts/regression/<model>.joblib   fitted preprocessing + model
    artifacts/regression/metadata.json    selected model, features, versions

A booking is given as a plain dict of source columns, e.g. from a form.
`booking_from_form` turns the friendlier form fields (an arrival date)
into the exact columns the model was trained on.
"""

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing.regression import (
    M2_CATEGORICAL_FEATURES,
    M2_FEATURES,
    to_model_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "regression"

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]


class ArtifactsMissingError(FileNotFoundError):
    """Raised when the models have not been trained/saved yet."""


def artifacts_available():
    return (ARTIFACT_DIR / "metadata.json").exists()


@lru_cache(maxsize=1)
def load_metadata():
    path = ARTIFACT_DIR / "metadata.json"
    if not path.exists():
        raise ArtifactsMissingError(
            "No saved regression models found. Run "
            "'python -m src.regression.final_model' first."
        )
    with open(path) as file:
        return json.load(file)


@lru_cache(maxsize=None)
def load_model(name=None):
    """Load a saved pipeline (the deployed model by default)."""
    name = name or load_metadata()["selected_model"]
    path = ARTIFACT_DIR / f"{name}.joblib"
    if not path.exists():
        raise ArtifactsMissingError(f"Missing artifact: {path}")
    return joblib.load(path)


def clear_cache():
    """Forget loaded models (after they have been retrained)."""
    load_metadata.cache_clear()
    load_model.cache_clear()


def dataset_week_number(day):
    """Week number as used in H2: weeks start on Sunday and week 1 is
    the week containing 1 January (matches all 79,330 H2 rows)."""
    jan_first = date(day.year, 1, 1)
    offset = (jan_first.weekday() + 1) % 7  # days since the previous Sunday
    return (day.timetuple().tm_yday - 1 + offset) // 7 + 1


def booking_from_form(arrival_date, **fields):
    """Build a model-ready booking dict from an arrival date + other fields.

    The three arrival-date columns are derived from `arrival_date` so they
    are always consistent with each other.
    """
    booking = dict(fields)
    booking["ArrivalDateMonth"] = MONTH_NAMES[arrival_date.month - 1]
    booking["ArrivalDateWeekNumber"] = dataset_week_number(arrival_date)
    booking["ArrivalDateDayOfMonth"] = arrival_date.day
    return booking


def _as_frame(booking):
    missing = [column for column in M2_FEATURES if column not in booking]
    if missing:
        raise ValueError(f"Booking is missing fields: {missing}")
    return to_model_inputs(pd.DataFrame([booking]))


def predict_adr(booking, model_name=None):
    """Predicted ADR for one booking (dict of source columns)."""
    return float(load_model(model_name).predict(_as_frame(booking))[0])


def predict_adr_all(booking):
    """Predictions of every saved finalist, deployed model first."""
    metadata = load_metadata()
    order = [metadata["selected_model"]] + [
        name for name in metadata["finalists"]
        if name != metadata["selected_model"]
    ]
    return {name: predict_adr(booking, name) for name in order}


def category_options():
    """Categories the deployed model learned, per categorical column.

    Read from the fitted one-hot encoder, so the form offers exactly the
    values seen in training (any other value is treated as infrequent).
    """
    encoder = (
        load_model().named_steps["preprocessor"]
        .named_steps["columns"].named_transformers_["cat"]
    )
    return {
        column: sorted(str(value) for value in values)
        for column, values in zip(M2_CATEGORICAL_FEATURES, encoder.categories_)
    }


EXAMPLE_BOOKING = booking_from_form(
    date(2017, 8, 10),
    LeadTime=30,
    StaysInWeekendNights=1,
    StaysInWeekNights=2,
    Adults=2,
    Children=0,
    Babies=0,
    IsRepeatedGuest=0,
    PreviousCancellations=0,
    PreviousBookingsNotCanceled=0,
    Meal="BB",
    Country="PRT",
    MarketSegment="Online TA",
    DistributionChannel="TA/TO",
    ReservedRoomType="A",
    DepositType="No Deposit",
    CustomerType="Transient",
    Agent="9",
    Company="NULL",
)


def main():
    """Command-line check: predict the example booking with every model."""
    print("Example booking:")
    for key, value in EXAMPLE_BOOKING.items():
        print(f"  {key}: {value}")
    print()
    selected = load_metadata()["selected_model"]
    for name, value in predict_adr_all(EXAMPLE_BOOKING).items():
        marker = "  <- deployed" if name == selected else ""
        print(f"{name:<15} predicted ADR: {value:7.2f}{marker}")


if __name__ == "__main__":
    main()
