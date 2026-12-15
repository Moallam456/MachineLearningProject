"""Regression models, tuning search spaces and the experiment protocol.

Every model is wrapped in the same pipeline:
    Milestone 2 preprocessor  ->  regressor

Model list (14 configurations in total):
    References (no tuning): mean predictor, linear regression
    Six model families, each as baseline (library defaults) and tuned:
        Ridge, KNN, Random Forest, XGBoost, MLP, SVR (RBF kernel)

Protocol (decision D4):
    - Tuning: RandomizedSearchCV on the training split only.
    - Cross-validation: 3 time-ordered folds. Each fold trains on all
      arrival dates before a 2-month validation block (Jul-Aug,
      Sep-Oct, Nov-Dec 2016), so every fold has at least 12 months of
      history and has seen every month of the year. Folds with less
      history made unregularised models fail on unseen months
      (e.g. linear regression MAE 50-76 vs 20 for the mean predictor)
      and would have distorted tuning. Folds are cut at month
      boundaries, so bookings arriving on the same day (often
      identical group bookings) never sit on both sides of a fold.
    - Optimisation metric: MAE (in ADR currency units).
    - Model selection: validation-split MAE of the tuned models.
    - The test split is used once, by the final model only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.preprocessing.regression import RANDOM_STATE, build_m2_preprocessor


# ---------------------------------------------------------------------------
# Experiment protocol
# ---------------------------------------------------------------------------

CV_SPLITS = 3
CV_BLOCK_MONTHS = 2
MIN_TRAINING_MONTHS = 12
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


def time_ordered_folds(
    dates,
    n_splits=CV_SPLITS,
    block_months=CV_BLOCK_MONTHS,
    min_training_months=MIN_TRAINING_MONTHS,
):
    """Return (train_idx, validation_idx) pairs for time-ordered CV.

    The last `n_splits` blocks of `block_months` calendar months are the
    validation blocks; each fold trains on every row before its block
    (an expanding window). Blocks start on the first day of a month, so
    one arrival date always falls on one side of a fold.
    """
    dates = pd.to_datetime(pd.Series(np.asarray(dates)))
    first_month = dates.min().to_period("M").to_timestamp()
    end = (dates.max().to_period("M") + 1).to_timestamp()

    folds = []
    for k in range(n_splits, 0, -1):
        valid_start = end - pd.DateOffset(months=k * block_months)
        valid_end = valid_start + pd.DateOffset(months=block_months)

        history_months = (
            (valid_start.year - first_month.year) * 12
            + valid_start.month - first_month.month
        )
        if history_months < min_training_months:
            raise ValueError(
                f"Fold starting {valid_start.date()} has only "
                f"{history_months} months of training history."
            )

        train_rows = np.flatnonzero(dates < valid_start)
        valid_rows = np.flatnonzero(
            (dates >= valid_start) & (dates < valid_end)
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


DEFAULT_TUNING_DIR = (
    Path(__file__).resolve().parents[2]
    / "outputs" / "metrics" / "regression" / "tuning"
)


def tuned_estimator(name, tuning_dir=DEFAULT_TUNING_DIR):
    """Unfitted estimator with the best hyperparameters found by tuning.

    Reads <name>_best_params.json written by run_experiments.py.
    """
    params_file = Path(tuning_dir) / f"{name}_best_params.json"
    if not params_file.exists():
        raise FileNotFoundError(
            f"{params_file} not found - run "
            f"'python -m src.regression.run_experiments --model {name}' first."
        )

    with open(params_file) as file:
        params = json.load(file)

    # JSON has no tuples; MLP layer sizes must be a tuple.
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])

    estimator = clone(tunable_models()[name]["baseline"])
    return estimator.set_params(**params)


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
