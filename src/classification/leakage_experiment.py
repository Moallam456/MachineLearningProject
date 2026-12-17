"""Leakage experiment: what excluded columns and a random split would add.

Shows, with numbers, why the classification inputs and the chronological
split were chosen (leakage audit, decision C3). The tuned XGBoost settings
are used for every variant; only the inputs or the split change:

    chosen inputs, chronological split        (the setup actually used)
    + DepositType / + Country / + both        (columns excluded as unreliable)
    + post-booking columns                    (parking, requests, changes,
                                               room changed at check-in)
    chosen inputs, random split               (same rows, shuffled split)
    Milestone 1 inputs, random split          (roughly the Milestone 1 setup,
                                               without its IQR filtering)

Chronological variants: train on the training split, score on validation.
Random-split variants: a stratified random 80/20 split of training +
validation rows. The test split is never used.

Usage:
    python -m src.classification.leakage_experiment
"""

import os

os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.models import tuned_estimator
from src.classification.run_experiments import best_f1_threshold, classification_scores
from src.data.clean_h2 import load_and_clean_h2
from src.data.split_h2 import split_h2
from src.preprocessing.classification import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_NUMERIC_FEATURES,
    TARGET,
)
from src.preprocessing.regression import (
    DEFAULT_MIN_CATEGORY_FREQUENCY,
    arrival_dates,
    RANDOM_STATE,
    UNKNOWN_CATEGORY,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = (
    PROJECT_ROOT / "outputs" / "metrics" / "classification" / "leakage_experiment.csv"
)
MODEL = "xgboost"

POST_BOOKING_NUMERIC = [
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "BookingChanges",
    "RoomChangedAtCheckIn",
]
MILESTONE1_NUMERIC = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]
MILESTONE1_CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "Agent", "CustomerType",
]


def prepare(df):
    df = df.copy()
    df["RoomChangedAtCheckIn"] = (
        df["ReservedRoomType"] != df["AssignedRoomType"]
    ).astype(int)
    for column in set(CLASSIFICATION_CATEGORICAL_FEATURES + MILESTONE1_CATEGORICAL
                      + ["Country", "DepositType"]):
        values = df[column].astype("object")
        df[column] = values.where(values.notna(), UNKNOWN_CATEGORY).astype(str)
    return df


def pipeline(numeric, categorical):
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=DEFAULT_MIN_CATEGORY_FREQUENCY,
                              sparse_output=False), categorical),
    ])
    return Pipeline([("preprocessor", preprocessor),
                     ("model", clone(tuned_estimator(MODEL)))])


def evaluate(name, split, numeric, categorical, train, valid):
    model = pipeline(numeric, categorical)
    model.fit(train[numeric + categorical], train[TARGET])
    probability = model.predict_proba(valid[numeric + categorical])[:, 1]
    threshold = best_f1_threshold(valid[TARGET], probability)
    scores = classification_scores(valid[TARGET], probability, threshold)
    print(f"{name:<45} {split:<14} ROC-AUC {scores['ROC_AUC']:.3f}", flush=True)
    return {
        "variant": name,
        "split": split,
        "ROC_AUC": scores["ROC_AUC"],
        "PR_AUC": scores["PR_AUC"],
        "F1_at_best_threshold": scores["F1"],
        "Accuracy_at_best_threshold": scores["Accuracy"],
    }


def main():
    warnings.filterwarnings("ignore")
    df = prepare(load_and_clean_h2(PROJECT_ROOT / "data" / "raw" / "H2.csv"))
    train, valid, _ = split_h2(df)  # the test part is not used
    # Same row order as the main pipeline (sorted by arrival date), so the
    # "used" variant reproduces the main validation result exactly.
    train = train.iloc[np.argsort(arrival_dates(train).to_numpy(), kind="stable")]
    valid = valid.iloc[np.argsort(arrival_dates(valid).to_numpy(), kind="stable")]

    num, cat = CLASSIFICATION_NUMERIC_FEATURES, CLASSIFICATION_CATEGORICAL_FEATURES
    chrono = "chronological"
    rows = [
        evaluate("Chosen inputs (used)", chrono, num, cat, train, valid),
        evaluate("+ DepositType", chrono, num, cat + ["DepositType"], train, valid),
        evaluate("+ Country", chrono, num, cat + ["Country"], train, valid),
        evaluate("+ DepositType + Country", chrono, num,
                 cat + ["DepositType", "Country"], train, valid),
        evaluate("+ post-booking columns", chrono, num + POST_BOOKING_NUMERIC,
                 cat, train, valid),
    ]

    pooled = pd.concat([train, valid])
    random_train, random_valid = train_test_split(
        pooled, test_size=0.2, random_state=RANDOM_STATE,
        stratify=pooled[TARGET],
    )
    rows += [
        evaluate("Chosen inputs", "random", num, cat, random_train, random_valid),
        evaluate("Milestone 1 inputs", "random", MILESTONE1_NUMERIC,
                 MILESTONE1_CATEGORICAL, random_train, random_valid),
    ]

    results = pd.DataFrame(rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)
    print()
    print(results.round(3).to_string(index=False))
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
