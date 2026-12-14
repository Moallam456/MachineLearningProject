"""Regression models, tuning search spaces and the experiment protocol.

Every model is wrapped in the same pipeline:
    Milestone 2 preprocessor  ->  regressor

Model list (14 configurations in total):
    References (no tuning): mean predictor, linear regression
    Six model families, each as baseline (library defaults) and tuned:
        Ridge, KNN, Random Forest, XGBoost, MLP, SVR (RBF kernel)

Protocol (decision D4):
    - Tuning: RandomizedSearchCV on the training split only.
    - Cross-validation: 5 time-ordered folds; each fold trains on
      earlier arrival dates and validates on later ones. Folds are cut
      at date boundaries, so bookings arriving on the same day (often
      identical group bookings) never sit on both sides of a fold.
    - Optimisation metric: MAE (in ADR currency units).
    - Model selection: validation-split MAE of the tuned models.
    - The test split is used once, by the final model only.
"""

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.preprocessing.regression import RANDOM_STATE, build_m2_preprocessor


# ---------------------------------------------------------------------------
# Experiment protocol
# ---------------------------------------------------------------------------

CV_SPLITS = 5
OPTIMISATION_METRIC = "neg_mean_absolute_error"

# Metrics recorded during cross-validation (sklearn reports errors as
# negative numbers so that "higher is better" holds for every scorer).
CV_SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}

# SVR training time grows roughly with the square of the number of rows
# (about 13 s for 10k rows and 48 s for 20k in our timing check), so SVR
# is trained and tuned on a fixed random subset of the training split.
SVR_TRAINING_ROWS = 10_000


def time_ordered_folds(dates, n_splits=CV_SPLITS):
    """Return (train_idx, validation_idx) pairs for time-ordered CV.

    `dates` must be sorted (load_regression_splits guarantees this).
    Folds are built on the list of distinct arrival dates, then mapped
    back to rows, so one arrival date always falls in a single fold.
    """
    dates = np.asarray(dates)
    unique_dates = np.unique(dates)

    folds = []
    for train_dates_idx, valid_dates_idx in TimeSeriesSplit(
        n_splits=n_splits
    ).split(unique_dates):
        last_train_date = unique_dates[train_dates_idx[-1]]
        first_valid_date = unique_dates[valid_dates_idx[0]]
        last_valid_date = unique_dates[valid_dates_idx[-1]]

        train_rows = np.flatnonzero(dates <= last_train_date)
        valid_rows = np.flatnonzero(
            (dates >= first_valid_date) & (dates <= last_valid_date)
        )
        folds.append((train_rows, valid_rows))

    return folds


def make_pipeline(regressor, pca_components=None):
    """Preprocessor + regressor in one pipeline (refitted in every fold)."""
    return Pipeline(
        steps=[
            ("preprocessor", build_m2_preprocessor(pca_components)),
            ("model", regressor),
        ]
    )


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
#
# Each tunable model has:
#   baseline       - library defaults (plus a fixed seed / threads)
#   search_space   - hyperparameter distributions for RandomizedSearchCV;
#                    keys use the "model__" prefix of the pipeline step
#   n_iter         - number of random configurations tried; smaller for
#                    the slow models so tuning stays practical
#   max_train_rows - None for the full training split, or a row limit
#
# Search-space ranges are on the original ADR scale (the target is not
# rescaled: a check showed no consistent gain for MLP or SVR from doing so).

REFERENCE_MODELS = {
    "mean_predictor": DummyRegressor(strategy="mean"),
    "linear_regression": LinearRegression(),
}


def tunable_models():
    """Fresh, unfitted baseline estimators with their search settings."""
    return {
        "ridge": {
            "baseline": Ridge(random_state=RANDOM_STATE),
            "search_space": {
                "model__alpha": loguniform(1e-3, 1e3),
            },
            "n_iter": 30,
            "max_train_rows": None,
        },
        "knn": {
            "baseline": KNeighborsRegressor(n_jobs=-1),
            "search_space": {
                "model__n_neighbors": randint(3, 61),
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
            "n_iter": 20,
            "max_train_rows": None,
        },
        "random_forest": {
            "baseline": RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "search_space": {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [None, 10, 20, 30],
                "model__min_samples_leaf": [1, 2, 5, 10],
                "model__max_features": ["sqrt", 0.3, 0.5, 1.0],
            },
            "n_iter": 20,
            "max_train_rows": None,
        },
        "xgboost": {
            "baseline": XGBRegressor(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "search_space": {
                "model__n_estimators": randint(200, 1501),
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_depth": randint(3, 11),
                "model__min_child_weight": loguniform(1, 20),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__reg_lambda": loguniform(1e-2, 10),
            },
            "n_iter": 40,
            "max_train_rows": None,
        },
        "mlp": {
            # early_stopping is a fixed training setting for both versions:
            # it holds out 10% of the fold to stop training once the score
            # stops improving, which keeps run time practical.
            "baseline": MLPRegressor(
                random_state=RANDOM_STATE, early_stopping=True
            ),
            "search_space": {
                "model__hidden_layer_sizes": [
                    (64,), (128,), (64, 32), (128, 64), (256, 128),
                ],
                "model__alpha": loguniform(1e-5, 1e-1),
                "model__learning_rate_init": loguniform(1e-4, 1e-2),
                "model__batch_size": [64, 128, 256],
            },
            "n_iter": 15,
            "max_train_rows": None,
        },
        "svr": {
            "baseline": SVR(kernel="rbf"),
            "search_space": {
                "model__C": loguniform(1, 1e3),
                "model__epsilon": loguniform(0.1, 20),
                "model__gamma": loguniform(1e-4, 1e-1),
            },
            "n_iter": 15,
            "max_train_rows": SVR_TRAINING_ROWS,
        },
    }


def describe_search_values(values):
    """Readable text for a list or a scipy distribution (for the report)."""
    if isinstance(values, list):
        return str(values)

    name = values.dist.name
    args = values.args
    if name == "loguniform":
        return f"log-uniform between {args[0]:g} and {args[1]:g}"
    if name == "randint":
        return f"integers {args[0]} to {args[1] - 1}"
    if name == "uniform":
        return f"uniform between {args[0]:g} and {args[0] + args[1]:g}"
    return f"{name}{args}"


def search_space_table():
    """One row per (model, hyperparameter) for the report."""
    rows = []
    for name, spec in tunable_models().items():
        for parameter, values in spec["search_space"].items():
            rows.append(
                {
                    "model": name,
                    "hyperparameter": parameter.removeprefix("model__"),
                    "search_values": describe_search_values(values),
                    "n_iter": spec["n_iter"],
                    "training_rows": spec["max_train_rows"] or "all",
                }
            )
    return rows


def main():
    """Print the registry so it can be checked without training anything."""
    print("Reference models:", ", ".join(REFERENCE_MODELS))
    print()
    for name, spec in tunable_models().items():
        rows = spec["max_train_rows"] or "all"
        print(f"{name}: n_iter={spec['n_iter']}, training rows={rows}")
        for parameter, values in spec["search_space"].items():
            short_name = parameter.removeprefix("model__")
            print(f"    {short_name}: {describe_search_values(values)}")

    total = len(REFERENCE_MODELS) + 2 * len(tunable_models())
    print(f"\nTotal configurations: {total}")


if __name__ == "__main__":
    main()
