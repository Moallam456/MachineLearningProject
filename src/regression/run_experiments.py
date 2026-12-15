"""Run the regression experiments: references, baselines and tuned models.

For every configuration the script records:
    - time-ordered cross-validation scores on the training split
      (mean and standard deviation over the 5 folds),
    - training-split and validation-split scores of the model refitted
      on the whole training split,
    - fit / tuning time and the hyperparameters used.

The test split is never loaded into a model here.

Usage (from the repository root):
    python -m src.regression.run_experiments --model all
    python -m src.regression.run_experiments --model xgboost
    python -m src.regression.run_experiments --model references

Each model writes its own result files, so models can be run one at a
time; the combined comparison table is rebuilt after every run.
"""

import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RandomizedSearchCV, cross_validate

from src.evaluation.regression_metrics import calculate_regression_metrics
from src.preprocessing.regression import RANDOM_STATE, load_regression_splits
from src.regression.models import (
    CV_SCORING,
    REFERENCE_MODELS,
    make_pipeline,
    search_space_table,
    time_ordered_folds,
    tunable_models,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "regression"
TUNING_DIR = METRICS_DIR / "tuning"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def limit_rows(X, y, dates, max_rows):
    """Fixed random subset (same seed every run), kept in date order."""
    if max_rows is None or max_rows >= len(X):
        return X, y, dates

    rng = np.random.default_rng(RANDOM_STATE)
    rows = np.sort(rng.choice(len(X), size=max_rows, replace=False))
    return (
        X.iloc[rows].reset_index(drop=True),
        y[rows],
        dates.iloc[rows].reset_index(drop=True),
    )


def summarise_cv(cv_scores, prefix="test_"):
    """Mean and std of each CV metric, with errors turned positive."""
    summary = {}
    for metric in CV_SCORING:
        values = np.asarray(cv_scores[f"{prefix}{metric}"], dtype=float)
        if metric != "R2":
            values = -values  # sklearn stores errors as negatives
        summary[f"cv_{metric}_mean"] = values.mean()
        summary[f"cv_{metric}_std"] = values.std()
    return summary


def split_scores(pipeline, X, y, split_name):
    """MAE, MSE, RMSE and R2 of a fitted pipeline on one split."""
    metrics = calculate_regression_metrics(y, pipeline.predict(X))
    return {
        f"{split_name}_{name}": value
        for name, value in metrics.items()
        if name != "J"
    }


def model_parameters(pipeline):
    """The regressor's own hyperparameters, as JSON text."""
    params = pipeline.named_steps["model"].get_params()
    return json.dumps(
        {key: params[key] for key in sorted(params)}, default=str
    )


def search_n_jobs(estimator):
    """Parallelise the search only if the model does not do it itself."""
    return 1 if "n_jobs" in estimator.get_params() else -1


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def evaluate_fixed(name, version, estimator, data, n_jobs=-1):
    """CV + refit + scores for a configuration without tuning."""
    X, y, dates, X_val, y_val = data
    pipeline = make_pipeline(clone(estimator))
    folds = time_ordered_folds(dates)

    print(f"[{name} / {version}] cross-validating ...", flush=True)
    cv_scores = cross_validate(
        pipeline, X, y, cv=folds, scoring=CV_SCORING, n_jobs=n_jobs
    )

    start = perf_counter()
    pipeline.fit(X, y)
    fit_seconds = perf_counter() - start

    row = {"model": name, "version": version, "training_rows": len(X)}
    row.update(summarise_cv(cv_scores))
    row.update(split_scores(pipeline, X, y, "train"))
    row.update(split_scores(pipeline, X_val, y_val, "validation"))
    row.update(
        {
            "fit_seconds": fit_seconds,
            "tuning_seconds": 0.0,
            "n_configurations_tried": 1,
            "hyperparameters": model_parameters(pipeline),
        }
    )
    return row


def evaluate_tuned(name, spec, data, n_iter_override=None):
    """Randomised search with time-ordered CV, then refit + scores."""
    X, y, dates, X_val, y_val = data
    pipeline = make_pipeline(clone(spec["baseline"]))
    n_iter = n_iter_override or spec["n_iter"]

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=spec["search_space"],
        n_iter=n_iter,
        scoring=CV_SCORING,
        refit="MAE",  # optimisation metric (D4)
        cv=time_ordered_folds(dates),
        random_state=RANDOM_STATE,
        n_jobs=search_n_jobs(spec["baseline"]),
        verbose=1,
    )

    print(f"[{name} / tuned] searching {n_iter} configurations ...", flush=True)
    start = perf_counter()
    search.fit(X, y)
    tuning_seconds = perf_counter() - start

    best_pipeline = search.best_estimator_  # already refitted on all of X

    # Every configuration tried, for the report and the application.
    trials = pd.DataFrame(search.cv_results_)
    keep = [c for c in trials.columns if c.startswith("param_")] + [
        "mean_test_MAE", "std_test_MAE", "mean_test_RMSE",
        "mean_test_R2", "mean_fit_time", "rank_test_MAE",
    ]
    trials = trials[keep].sort_values("rank_test_MAE")
    for column in ["mean_test_MAE", "mean_test_RMSE"]:
        trials[column] = -trials[column]
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    trials.to_csv(TUNING_DIR / f"{name}_search_trials.csv", index=False)

    best_params = {
        key.removeprefix("model__"): value
        for key, value in search.best_params_.items()
    }
    with open(TUNING_DIR / f"{name}_best_params.json", "w") as file:
        json.dump(best_params, file, indent=2, default=str)

    best = search.best_index_
    cv_best = {
        f"test_{metric}": [
            search.cv_results_[f"split{i}_test_{metric}"][best]
            for i in range(len(search.cv))
        ]
        for metric in CV_SCORING
    }

    row = {"model": name, "version": "tuned", "training_rows": len(X)}
    row.update(summarise_cv(cv_best))
    row.update(split_scores(best_pipeline, X, y, "train"))
    row.update(split_scores(best_pipeline, X_val, y_val, "validation"))
    row.update(
        {
            "fit_seconds": search.refit_time_,
            "tuning_seconds": tuning_seconds,
            "n_configurations_tried": n_iter,
            "hyperparameters": model_parameters(best_pipeline),
        }
    )
    print(f"[{name} / tuned] best: {best_params}", flush=True)
    return row


def run_model(name, splits, n_iter_override=None):
    """Run one model family (or the references) and save its results."""
    X_train, y_train, dates_train = splits["train"]
    X_val, y_val, _ = splits["validation"]

    if name == "references":
        data = (X_train, y_train, dates_train, X_val, y_val)
        rows = [
            evaluate_fixed(ref_name, "reference", estimator, data)
            for ref_name, estimator in REFERENCE_MODELS.items()
        ]
    else:
        spec = tunable_models()[name]
        X, y, dates = limit_rows(
            X_train, y_train, dates_train, spec["max_train_rows"]
        )
        data = (X, y, dates, X_val, y_val)
        rows = [
            evaluate_fixed(
                name, "baseline", spec["baseline"], data,
                n_jobs=search_n_jobs(spec["baseline"]),
            ),
            evaluate_tuned(name, spec, data, n_iter_override),
        ]

    results = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(METRICS_DIR / f"results_{name}.csv", index=False)
    return results


def rebuild_comparison():
    """Combine all saved per-model results into one comparison table."""
    order = ["references"] + list(tunable_models())
    parts = [
        pd.read_csv(METRICS_DIR / f"results_{name}.csv")
        for name in order
        if (METRICS_DIR / f"results_{name}.csv").exists()
    ]
    if not parts:
        return None

    comparison = pd.concat(parts, ignore_index=True)
    comparison.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    pd.DataFrame(search_space_table()).to_csv(
        METRICS_DIR / "search_spaces.csv", index=False
    )
    return comparison


def main():
    choices = ["all", "references"] + list(tunable_models())

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=choices, default="all")
    parser.add_argument(
        "--n-iter", type=int, default=None,
        help="Override the number of search trials (quick checks only; "
             "reported results use the values in models.py).",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    splits, _ = load_regression_splits()
    names = choices[1:] if args.model == "all" else [args.model]

    for name in names:
        start = perf_counter()
        run_model(name, splits, args.n_iter)
        print(f"== {name} finished in {perf_counter() - start:.0f} s\n")

    comparison = rebuild_comparison()
    columns = [
        "model", "version", "cv_MAE_mean", "cv_MAE_std",
        "validation_MAE", "validation_RMSE", "validation_R2",
        "train_MAE", "tuning_seconds",
    ]
    print(comparison[columns].round(3).to_string(index=False))
    print(f"\nSaved results to: {METRICS_DIR}")


if __name__ == "__main__":
    main()
