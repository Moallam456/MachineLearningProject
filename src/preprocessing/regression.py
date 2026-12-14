"""Regression (ADR) data preparation and preprocessing.

This module has two parts:

1. Milestone 1 definitions (FEATURES, build_regression_preprocessor).
   They are kept unchanged so the Milestone 1 scripts still reproduce
   their saved results.

2. Milestone 2 definitions, used by every Milestone 2 regression script:
   - the leakage-audited feature lists (decision D1),
   - the row rules that define the prediction target (decision D2),
   - a single function that prepares inputs the same way for training
     and for prediction in the application,
   - the preprocessor factory, with optional PCA.

Prediction point (D1): the moment a booking is created/confirmed in the
hotel system. Only information known at that moment may be used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.clean_h2 import load_and_clean_h2
from src.data.split_h2 import MONTH_NUMBERS, split_h2


TARGET = "ADR"
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Part 1 - Milestone 1 (unchanged)
# ---------------------------------------------------------------------------

NUMERIC_FEATURES = [
    "LeadTime",
    "Adults",
    "Children",
    "Babies",
    "StaysInWeekendNights",
    "StaysInWeekNights",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "ReservedRoomType",
    "Meal",
    "MarketSegment",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_regression_preprocessor():
    """Milestone 1 preprocessor (kept for reproducing Milestone 1)."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_encoder = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_encoder, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Part 2 - Milestone 2
# ---------------------------------------------------------------------------

# D1: inputs known when the booking is created.
M2_NUMERIC_FEATURES = [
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

M2_CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
    "Agent",
    "Company",
]

M2_FEATURES = M2_NUMERIC_FEATURES + M2_CATEGORICAL_FEATURES

# D1: every source column that is NOT used, with the reason.
# This is the regression part of the leakage audit.
M2_EXCLUDED_COLUMNS = {
    "ADR": "Target variable.",
    "IsCanceled": "Outcome decided after the booking is made (future).",
    "ReservationStatus": "Final booking outcome (future).",
    "ReservationStatusDate": "Date of the final status (future).",
    "AssignedRoomType": "Decided at check-in, may include upgrades (future).",
    "BookingChanges": "Counts amendments made until check-in (future).",
    "TotalOfSpecialRequests": (
        "Final count; requests can be added after booking (future)."
    ),
    "RequiredCarParkingSpaces": (
        "Often requested later or at arrival (future)."
    ),
    "DaysInWaitingList": (
        "Only complete once the booking leaves the waiting list; "
        "excluded to keep the prediction point at booking creation."
    ),
    "ArrivalDateYear": (
        "Test years are later than all training years; a model cannot "
        "learn an unseen year (see the D3 trend experiment)."
    ),
}

# D2: rules that define which bookings the model predicts.
# These are fixed rules (nothing is learned from the data), so applying
# them to all splits does not leak information between splits.
MAX_VALID_ADR = 1000  # only one booking (ADR 5400) exceeds this; next is 510

DEFAULT_MIN_CATEGORY_FREQUENCY = 20
UNKNOWN_CATEGORY = "Unknown"


def apply_regression_row_rules(df):
    """Keep paid stays with a plausible ADR.

    Returns the filtered frame and a table describing what was removed.
    ADR = 0 covers complimentary stays and all zero-night bookings.
    """
    total_nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]

    zero_or_negative = df[TARGET] <= 0
    above_cap = df[TARGET] > MAX_VALID_ADR
    keep = ~zero_or_negative & ~above_cap

    summary = pd.DataFrame(
        [
            {"rule": "rows_before", "rows": len(df)},
            {"rule": "ADR <= 0 (removed)", "rows": int(zero_or_negative.sum())},
            {
                "rule": "  of which zero-night bookings",
                "rows": int((zero_or_negative & (total_nights == 0)).sum()),
            },
            {
                "rule": f"ADR > {MAX_VALID_ADR} (removed)",
                "rows": int(above_cap.sum()),
            },
            {"rule": "rows_after", "rows": int(keep.sum())},
        ]
    )

    return df.loc[keep].copy(), summary


def arrival_dates(df):
    """Arrival date of every booking as a datetime Series."""
    return pd.to_datetime(
        {
            "year": df["ArrivalDateYear"],
            "month": df["ArrivalDateMonth"].map(MONTH_NUMBERS),
            "day": df["ArrivalDateDayOfMonth"],
        }
    )


def to_model_inputs(df):
    """Select the M2 inputs and give them consistent types.

    The same function is used for training data and for a booking typed
    into the application, so both reach the model in the same form.
    Only fixed rules are applied here; anything learned from data
    (medians, scaling, category lists) happens inside the pipeline.
    """
    X = pd.DataFrame(df, copy=True).reindex(columns=M2_FEATURES)

    for column in M2_NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce").astype(float)

    for column in M2_CATEGORICAL_FEATURES:
        values = X[column].astype("object")
        values = values.where(values.notna(), UNKNOWN_CATEGORY)
        X[column] = values.astype(str).str.strip()

    return X


def load_regression_splits(file_path=None):
    """Load H2, apply the D2 row rules and return the three splits.

    Each split is sorted by arrival date, which time-ordered
    cross-validation (TimeSeriesSplit) relies on.

    Returns a dict with keys "train", "validation", "test"; each value
    is a (X, y, dates) tuple. Also returns the row-rule summary.
    """
    if file_path is None:
        project_root = Path(__file__).resolve().parents[2]
        file_path = project_root / "data" / "raw" / "H2.csv"

    df = load_and_clean_h2(file_path)
    df, rule_summary = apply_regression_row_rules(df)

    splits = {}
    for name, part in zip(
        ["train", "validation", "test"], split_h2(df)
    ):
        dates = arrival_dates(part)
        order = np.argsort(dates.to_numpy(), kind="stable")
        part = part.iloc[order]
        dates = dates.iloc[order]

        X = to_model_inputs(part).reset_index(drop=True)
        y = part[TARGET].to_numpy(dtype=float)
        splits[name] = (X, y, dates.reset_index(drop=True))

    return splits, rule_summary


def build_m2_preprocessor(
    pca_components=None,
    min_category_frequency=DEFAULT_MIN_CATEGORY_FREQUENCY,
):
    """Create a fresh, unfitted Milestone 2 preprocessor.

    Numeric: median imputation, then standardisation.
    Categorical: one-hot encoding. Categories seen fewer than
    `min_category_frequency` times in the training data are merged into
    one "infrequent" column; unseen categories at prediction time are
    also mapped there instead of causing an error.

    pca_components: None for no PCA, an int for a fixed number of
    components, or a float in (0, 1) for the share of variance to keep.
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

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, M2_NUMERIC_FEATURES),
            ("cat", categorical_encoder, M2_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    steps = [("columns", column_transformer)]
    if pca_components is not None:
        steps.append(
            (
                "pca",
                PCA(
                    n_components=pca_components,
                    random_state=RANDOM_STATE,
                ),
            )
        )

    return Pipeline(steps=steps)


def main():
    """Check the Milestone 2 preparation and save a row-rule summary."""
    project_root = Path(__file__).resolve().parents[2]

    # Leakage guard: no excluded column may be used as an input.
    overlap = set(M2_FEATURES) & set(M2_EXCLUDED_COLUMNS)
    if overlap:
        raise ValueError(f"Excluded columns used as inputs: {overlap}")

    splits, rule_summary = load_regression_splits()

    print("Row rules (D2):")
    print(rule_summary.to_string(index=False))

    # The test target is not summarised here: the test set stays
    # untouched until the single final evaluation.
    print("\nSplits after row rules:")
    for name, (X, y, dates) in splits.items():
        target_note = (
            "target hidden until final evaluation"
            if name == "test"
            else f"mean ADR {y.mean():7.2f}"
        )
        print(
            f"  {name:<10} {len(X):>6,} rows  "
            f"{dates.min().date()} to {dates.max().date()}  "
            f"{target_note}"
        )

    X_train, _, _ = splits["train"]
    X_validation, _, _ = splits["validation"]

    preprocessor = build_m2_preprocessor()
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_validation_prepared = preprocessor.transform(X_validation)

    print(
        f"\nInputs: {len(M2_NUMERIC_FEATURES)} numeric + "
        f"{len(M2_CATEGORICAL_FEATURES)} categorical source columns"
    )
    print("Encoded training shape:  ", X_train_prepared.shape)
    print("Encoded validation shape:", X_validation_prepared.shape)
    print(
        "All encoded values finite:",
        bool(
            np.isfinite(X_train_prepared).all()
            and np.isfinite(X_validation_prepared).all()
        ),
    )

    output_dir = project_root / "outputs" / "metrics" / "regression"
    output_dir.mkdir(parents=True, exist_ok=True)

    rule_summary.to_csv(output_dir / "row_rules_summary.csv", index=False)
    pd.DataFrame(
        [
            {"column": column, "reason_excluded": reason}
            for column, reason in M2_EXCLUDED_COLUMNS.items()
        ]
    ).to_csv(output_dir / "excluded_columns.csv", index=False)

    print(f"\nSaved summaries to: {output_dir}")


if __name__ == "__main__":
    main()
