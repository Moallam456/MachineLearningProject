"""Classification (IsCanceled) data preparation and preprocessing.

Milestone 2 replaces the Milestone 1 trial in "Trial 1/" (pre-filtered
Excel splits, random split). Everything here is built from H2.csv in code.

Decisions:
    C1  Prediction point: the moment the booking is created (same as the
        regression task), so only information known then is an input.
    C2  All 79,330 bookings, no outlier filtering; the same chronological
        split as regression (train up to Dec 2016, validation Jan-Apr 2017,
        test May-Aug 2017); duplicates kept (they share an arrival date,
        so the split keeps copies together).
    C3  Inputs: the regression booking-time inputs without Country and
        DepositType (see CLASSIFICATION_EXCLUDED_COLUMNS for every reason).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.clean_h2 import load_and_clean_h2
from src.data.split_h2 import split_h2
from src.preprocessing.regression import (
    DEFAULT_MIN_CATEGORY_FREQUENCY,
    RANDOM_STATE,
    UNKNOWN_CATEGORY,
    arrival_dates,
)


TARGET = "IsCanceled"

CLASSIFICATION_NUMERIC_FEATURES = [
    "LeadTime",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]

CLASSIFICATION_CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "CustomerType",
    "Agent",
    "Company",
]

CLASSIFICATION_FEATURES = (
    CLASSIFICATION_NUMERIC_FEATURES + CLASSIFICATION_CATEGORICAL_FEATURES
)

# Every source column that is NOT an input, with the reason (leakage audit).
CLASSIFICATION_EXCLUDED_COLUMNS = {
    "IsCanceled": "Target variable.",
    "ReservationStatus": (
        "Final status (Canceled / No-Show / Check-Out); equals the target."
    ),
    "ReservationStatusDate": "Date of the cancellation or check-out (future).",
    "AssignedRoomType": (
        "Set at check-in; bookings whose room changed cancel 5.8% vs 45%."
    ),
    "BookingChanges": "Counts amendments until check-in or cancellation.",
    "TotalOfSpecialRequests": (
        "Final count; requests keep arriving until the stay, so cancelled "
        "bookings collect fewer (55% vs about 21% cancel)."
    ),
    "RequiredCarParkingSpaces": (
        "Recorded at arrival: no booking with a parking space cancelled."
    ),
    "DaysInWaitingList": (
        "Only complete once the booking leaves the waiting list."
    ),
    "ADR": (
        "Final rate; predicted by the regression task, so treated as not "
        "known when the booking is created."
    ),
    "Country": (
        "Dataset authors: nationality is often only known at check-in, so "
        "cancelled bookings keep a default (PRT cancels 65% vs 20-30%)."
    ),
    "DepositType": (
        "Computed from payments made before arrival or cancellation; "
        "'Non Refund' bookings cancel 99.8% (block reservations)."
    ),
    "ArrivalDateYear": "Test years are later than all training years.",
}


def to_classification_inputs(df):
    """Select the inputs and give them consistent types.

    Used for training data and for a booking typed into the application.
    Only fixed rules are applied; anything learned happens in the pipeline.
    """
    X = pd.DataFrame(df, copy=True).reindex(columns=CLASSIFICATION_FEATURES)

    for column in CLASSIFICATION_NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce").astype(float)

    for column in CLASSIFICATION_CATEGORICAL_FEATURES:
        values = X[column].astype("object")
        values = values.where(values.notna(), UNKNOWN_CATEGORY)
        X[column] = values.astype(str).str.strip()

    return X


def load_classification_splits(file_path=None):
    """Load H2 and return the chronological splits, each sorted by date.

    Returns a dict with keys "train", "validation", "test"; each value is
    an (X, y, dates) tuple.
    """
    if file_path is None:
        project_root = Path(__file__).resolve().parents[2]
        file_path = project_root / "data" / "raw" / "H2.csv"

    df = load_and_clean_h2(file_path)

    splits = {}
    for name, part in zip(["train", "validation", "test"], split_h2(df)):
        dates = arrival_dates(part)
        order = np.argsort(dates.to_numpy(), kind="stable")
        part = part.iloc[order]
        dates = dates.iloc[order]

        X = to_classification_inputs(part).reset_index(drop=True)
        y = part[TARGET].to_numpy(dtype=int)
        splits[name] = (X, y, dates.reset_index(drop=True))

    return splits


def build_classification_preprocessor(
    reduction=None,
    min_category_frequency=DEFAULT_MIN_CATEGORY_FREQUENCY,
):
    """Create a fresh, unfitted classification preprocessor.

    reduction:
        None          original encoded features
        ("pca", v)    PCA keeping v (float share of variance or int count)
        ("lda", None) LDA projection; with two classes this is 1 component.
                      LDA uses the labels, so it is fitted on the training
                      rows of each fold only (it sits inside the pipeline).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=min_category_frequency,
        sparse_output=False,
    )

    steps = [
        (
            "columns",
            ColumnTransformer(
                transformers=[
                    ("num", numeric_pipeline, CLASSIFICATION_NUMERIC_FEATURES),
                    (
                        "cat",
                        categorical_encoder,
                        CLASSIFICATION_CATEGORICAL_FEATURES,
                    ),
                ],
                remainder="drop",
            ),
        )
    ]

    if reduction is not None:
        kind, value = reduction
        if kind == "pca":
            steps.append(
                ("pca", PCA(n_components=value, random_state=RANDOM_STATE))
            )
        elif kind == "lda":
            steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))
        else:
            raise ValueError(f"Unknown reduction: {kind}")

    return Pipeline(steps=steps)


def main():
    """Check the classification preparation and save the audit table."""
    project_root = Path(__file__).resolve().parents[2]

    overlap = set(CLASSIFICATION_FEATURES) & set(CLASSIFICATION_EXCLUDED_COLUMNS)
    if overlap:
        raise ValueError(f"Excluded columns used as inputs: {overlap}")

    splits = load_classification_splits()

    # The test target is not summarised: it stays untouched until the end.
    print("Chronological splits (all bookings, no filtering):")
    for name, (X, y, dates) in splits.items():
        note = (
            "target hidden until final evaluation"
            if name == "test"
            else f"cancellation rate {y.mean():.1%}"
        )
        print(
            f"  {name:<10} {len(X):>6,} rows  "
            f"{dates.min().date()} to {dates.max().date()}  {note}"
        )

    X_train, y_train, _ = splits["train"]
    X_validation, _, _ = splits["validation"]
    preprocessor = build_classification_preprocessor()
    encoded_train = preprocessor.fit_transform(X_train, y_train)
    encoded_validation = preprocessor.transform(X_validation)

    print(
        f"\nInputs: {len(CLASSIFICATION_NUMERIC_FEATURES)} numeric + "
        f"{len(CLASSIFICATION_CATEGORICAL_FEATURES)} categorical source columns"
    )
    print("Encoded training shape:  ", encoded_train.shape)
    print("Encoded validation shape:", encoded_validation.shape)

    output_dir = project_root / "outputs" / "metrics" / "classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"column": column, "reason_excluded": reason}
            for column, reason in CLASSIFICATION_EXCLUDED_COLUMNS.items()
        ]
    ).to_csv(output_dir / "excluded_columns.csv", index=False)
    print(f"\nSaved the excluded-columns table to: {output_dir}")


if __name__ == "__main__":
    main()
