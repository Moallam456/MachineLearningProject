"""Clustering (Milestone 2) data preparation and preprocessing.

Milestone 1 clustering files (src/clustering/preprocessing_clustering.py and
src/clustering/clustering.py) are left untouched so Milestone 1 results remain
reproducible.

This module defines the Milestone 2 leakage-audited clustering pipeline:
- Prediction/analysis point: booking creation/confirmation (no post-booking or
  outcome fields such as IsCanceled, ReservationStatus, AssignedRoomType, or
  BookingChanges).
- Row rules: deduplicate repeated group-booking rows, remove invalid ADR
  (< 0 or > 1000), zero-guest rows, and zero-night rows.
- Preprocessing: log1p + StandardScaler for skewed numeric variables,
  StandardScaler for regular numeric variables, cyclical sin/cos encoding for
  ArrivalDateMonth, and frequency-grouped OneHotEncoder for unordered
  categorical variables (eliminating artificial ordinal distances).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from src.data.clean_h2 import load_and_clean_h2
from src.data.split_h2 import MONTH_NUMBERS


RANDOM_STATE = 42
SAMPLE_SIZE_SILHOUETTE = 10_000
MAX_VALID_ADR = 1000.0
DEFAULT_MIN_CATEGORY_FREQUENCY = 50
UNKNOWN_CATEGORY = "Unknown"


SKEWED_NUMERIC_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
]

REGULAR_NUMERIC_FEATURES = [
    "ADR",
    "Adults",
    "Children",
]

SPARSE_NUMERIC_FEATURES = [
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "IsRepeatedGuest",
]

NUMERIC_FEATURES = (
    SKEWED_NUMERIC_FEATURES + REGULAR_NUMERIC_FEATURES + SPARSE_NUMERIC_FEATURES
)

SEASONAL_FEATURES = ["ArrivalDateMonth"]

CATEGORICAL_FEATURES = [
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
]

CLUSTERING_FEATURES = NUMERIC_FEATURES + SEASONAL_FEATURES + CATEGORICAL_FEATURES


# Full leakage & feature audit covering all excluded H2 source columns.
EXCLUDED_COLUMNS = {
    "IsCanceled": (
        "Supervised target / future outcome (direct leakage; never used as input "
        "or for hyperparameter selection)."
    ),
    "ReservationStatus": "Final booking outcome decided after booking (direct leakage).",
    "ReservationStatusDate": "Date of the final reservation status (future information).",
    "AssignedRoomType": (
        "Assigned at check-in and may reflect operational upgrades (future information)."
    ),
    "BookingChanges": (
        "Counts amendments made until check-in or cancellation (future information)."
    ),
    "TotalOfSpecialRequests": (
        "Final count; requests can be added later and indirectly correlate with "
        "non-cancellation."
    ),
    "RequiredCarParkingSpaces": (
        "Final count; often requested at/near arrival and indirectly correlates "
        "with non-cancellation."
    ),
    "DaysInWaitingList": (
        "Only complete once a booking leaves the waiting list; highly sparse (>95% zero)."
    ),
    "Country": (
        "High-cardinality ISO code (~160+ categories) that introduces sparse "
        "Euclidean distance noise under one-hot encoding."
    ),
    "Agent": "High-cardinality agency ID (~200+ categories); sparse identifier noise.",
    "Company": "High-cardinality corporate ID (mostly NULL); sparse identifier noise.",
    "ArrivalDateYear": (
        "Data collection year (2015-2017); excluded so clusters reflect booking "
        "behavior rather than calendar drift."
    ),
    "ArrivalDateWeekNumber": (
        "Redundant with cyclical ArrivalDateMonth; excluded to avoid double-weighting "
        "seasonality in Euclidean distance."
    ),
    "ArrivalDateDayOfMonth": (
        "Uniform day of month (1-31); adds non-segmenting calendar noise."
    ),
}


def log1p_nonnegative(X):
    """Apply log1p safely to non-negative numeric arrays."""
    arr = np.asarray(X, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


class CyclicalMonthEncoder(BaseEstimator, TransformerMixin):
    """Encode ArrivalDateMonth into continuous 2D cyclical coordinates (sin, cos)."""

    def fit(self, X, y=None):
        arr = np.asarray(X)
        self.n_features_in_ = arr.shape[1] if arr.ndim == 2 else 1
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        else:
            arr = np.asarray(X)
            series = pd.Series(arr[:, 0] if arr.ndim == 2 else arr)

        def _parse_month(val):
            if pd.isna(val):
                return 6.0
            s = str(val).strip()
            if s in MONTH_NUMBERS:
                return float(MONTH_NUMBERS[s])
            try:
                num = int(float(s))
                if 1 <= num <= 12:
                    return float(num)
            except ValueError:
                pass
            return 6.0

        months = series.map(_parse_month).to_numpy(dtype=float)
        angles = 2.0 * np.pi * (months - 1.0) / 12.0
        return np.column_stack([np.sin(angles), np.cos(angles)])

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["ArrivalMonthSin", "ArrivalMonthCos"], dtype=object)


def apply_clustering_row_rules(df):
    """Apply fixed, unsupervised cleaning rules to H2 for clustering.

    1. Remove exact duplicate rows so multi-room group bookings do not
       disproportionately pull cluster centroids.
    2. Remove invalid ADR (< 0 or > MAX_VALID_ADR, e.g. the single 5400 typo).
    3. Remove zero-guest bookings and zero-night bookings.
    """
    rows_raw = len(df)
    df_dedup = df.drop_duplicates().copy()
    duplicates_removed = rows_raw - len(df_dedup)

    bad_adr = (df_dedup["ADR"] < 0) | (df_dedup["ADR"] > MAX_VALID_ADR)
    total_guests = (
        df_dedup["Adults"]
        + df_dedup["Children"].fillna(0)
        + df_dedup["Babies"]
    )
    zero_guests = total_guests <= 0
    total_nights = (
        df_dedup["StaysInWeekendNights"] + df_dedup["StaysInWeekNights"]
    )
    zero_nights = total_nights <= 0

    keep = ~bad_adr & ~zero_guests & ~zero_nights
    df_clean = df_dedup.loc[keep].reset_index(drop=True)

    summary = pd.DataFrame(
        [
            {"rule": "rows_raw", "rows": int(rows_raw)},
            {"rule": "exact_duplicates_removed", "rows": int(duplicates_removed)},
            {"rule": "rows_after_dedup", "rows": int(len(df_dedup))},
            {
                "rule": f"invalid_adr_removed (<0 or >{int(MAX_VALID_ADR)})",
                "rows": int(bad_adr.sum()),
            },
            {"rule": "zero_guest_bookings_removed", "rows": int(zero_guests.sum())},
            {"rule": "zero_night_bookings_removed", "rows": int(zero_nights.sum())},
            {"rule": "rows_after_all_rules", "rows": int(len(df_clean))},
        ]
    )
    return df_clean, summary


def to_model_inputs(df):
    """Select the clustering inputs and normalize dtypes consistently."""
    X = pd.DataFrame(df, copy=True).reindex(columns=CLUSTERING_FEATURES)

    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce").astype(float)

    for column in SEASONAL_FEATURES + CATEGORICAL_FEATURES:
        values = X[column].astype("object")
        values = values.where(values.notna(), UNKNOWN_CATEGORY)
        X[column] = values.astype(str).str.strip()

    return X


def build_clustering_preprocessor(
    pca_components=None,
    min_category_frequency=DEFAULT_MIN_CATEGORY_FREQUENCY,
):
    """Create a fresh, unfitted Milestone 2 clustering preprocessor."""
    skewed_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(
                    log1p_nonnegative,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    regular_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    sparse_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(
                    log1p_nonnegative,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", MinMaxScaler()),
        ]
    )

    categorical_encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=min_category_frequency,
        sparse_output=False,
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("skewed_num", skewed_pipeline, SKEWED_NUMERIC_FEATURES),
            ("reg_num", regular_pipeline, REGULAR_NUMERIC_FEATURES),
            ("sparse_num", sparse_pipeline, SPARSE_NUMERIC_FEATURES),
            ("season", CyclicalMonthEncoder(), SEASONAL_FEATURES),
            ("cat", categorical_encoder, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    steps = [("columns", column_transformer)]
    if pca_components is not None:
        steps.append(
            (
                "pca",
                PCA(n_components=pca_components, random_state=RANDOM_STATE),
            )
        )
    return Pipeline(steps=steps)


def get_silhouette_sample_indices(
    n_rows,
    sample_size=SAMPLE_SIZE_SILHOUETTE,
    random_state=RANDOM_STATE,
):
    """Deterministic 10,000-row index sample shared across all clustering evaluations."""
    rng = np.random.default_rng(random_state)
    size = min(sample_size, n_rows)
    return np.sort(rng.choice(n_rows, size=size, replace=False))


def load_clustering_data(file_path=None):
    """Load H2, apply clustering row rules, and return (df_clean, X_raw, rule_summary)."""
    if file_path is None:
        project_root = Path(__file__).resolve().parents[2]
        file_path = project_root / "data" / "raw" / "H2.csv"

    df = load_and_clean_h2(file_path)
    df_clean, rule_summary = apply_clustering_row_rules(df)
    X_raw = to_model_inputs(df_clean)
    return df_clean, X_raw, rule_summary


def main():
    """Verify leakage-free clustering preprocessing and save preprocessor + audit CSVs."""
    project_root = Path(__file__).resolve().parents[2]

    overlap = set(CLUSTERING_FEATURES) & set(EXCLUDED_COLUMNS)
    if overlap:
        raise ValueError(f"Leakage guard failed: excluded columns in inputs: {overlap}")

    df_clean, X_raw, rule_summary = load_clustering_data()

    all_h2_cols = set(df_clean.columns)
    accounted = set(CLUSTERING_FEATURES) | set(EXCLUDED_COLUMNS)
    if accounted != all_h2_cols:
        missing = all_h2_cols - accounted
        extra = accounted - all_h2_cols
        raise ValueError(f"Column audit mismatch. Missing: {missing}, Extra: {extra}")

    preprocessor = build_clustering_preprocessor()
    X_prepared = preprocessor.fit_transform(X_raw)

    if not np.isfinite(X_prepared).all():
        raise ValueError("Prepared clustering matrix contains non-finite values.")

    feature_names = preprocessor.named_steps["columns"].get_feature_names_out()

    print("Row rules summary:")
    print(rule_summary.to_string(index=False))
    print(
        f"\nInputs: {len(NUMERIC_FEATURES)} numeric + "
        f"{len(SEASONAL_FEATURES)} seasonal + "
        f"{len(CATEGORICAL_FEATURES)} categorical = {len(CLUSTERING_FEATURES)} source columns"
    )
    print(f"Prepared clustering matrix shape: {X_prepared.shape}")
    print(f"All values finite: {bool(np.isfinite(X_prepared).all())}")
    print(f"Encoded feature count: {len(feature_names)}")

    artifact_dir = project_root / "artifacts" / "clustering"
    metrics_dir = project_root / "outputs" / "metrics" / "clustering"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, artifact_dir / "clustering_preprocessor.joblib")
    rule_summary.to_csv(metrics_dir / "row_rules_summary.csv", index=False)
    pd.DataFrame(
        [
            {"column": col, "reason_excluded": reason}
            for col, reason in EXCLUDED_COLUMNS.items()
        ]
    ).to_csv(metrics_dir / "excluded_columns.csv", index=False)

    print(f"\nSaved preprocessor to: {artifact_dir / 'clustering_preprocessor.joblib'}")
    print(f"Saved leakage audit & row rules to: {metrics_dir}")


if __name__ == "__main__":
    main()
