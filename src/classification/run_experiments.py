"""Run the classification experiments: reference, baselines, tuned models.

For every configuration the script records:
    - time-ordered cross-validation scores on the training split,
    - training and validation scores of the model refitted on the whole
      training split (threshold 0.5),
    - the decision threshold that maximises F1 on validation, with the
      validation scores at that threshold,
    - fit / tuning time and the hyperparameters used.

The test split is never used here.

Usage (from the repository root):
    python -m src.classification.run_experiments --model all
    python -m src.classification.run_experiments --model xgboost
    python -m src.classification.run_experiments --model references
"""

import os

# scikit-learn 1.9 deprecates SVC(probability=True) (removed in 1.11; this
# project pins 1.9.1). Hide that FutureWarning in the parallel workers too.
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, cross_validate

from src.classification.models import (
    CV_SCORING,
    REFERENCE_MODELS,
    make_pipeline,
    search_space_table,
    time_ordered_folds,
    tunable_models,
)
from src.preprocessing.classification import load_classification_splits
from src.preprocessing.regression import RANDOM_STATE
from src.regression.run_experiments import limit_rows


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "classification"
TUNING_DIR = METRICS_DIR / "tuning"
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def classification_scores(y_true, probability, threshold=0.5):
    """All required metrics for one split at one decision threshold."""
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "ROC_AUC": roc_auc_score(y_true, probability),
        "PR_AUC": average_precision_score(y_true, probability),
        "Accuracy": accuracy_score(y_true, predicted),
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall": recall_score(y_true, predicted, zero_division=0),
        "F1": f1_score(y_true, predicted, zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def best_f1_threshold(y_true, probability):
    """Threshold (0.05-0.95) with the highest F1 on the given split."""
    scores = [
        f1_score(y_true, (probability >= t).astype(int), zero_division=0)
        for t in THRESHOLDS
    ]
    best = int(np.argmax(scores))
    return float(THRESHOLDS[best])


def split_scores(pipeline, X, y, prefix, threshold=0.5):
    probability = pipeline.predict_proba(X)[:, 1]
    return {
        f"{prefix}_{name}": value
        for name, value in classification_scores(y, probability, threshold).items()
    }, probability


def summarise_cv(fold_scores):
    """Mean and std per metric from {metric: [fold values]}."""
    summary = {}
    for metric in CV_SCORING:
        values = np.asarray(fold_scores[metric], dtype=float)
        summary[f"cv_{metric}_mean"] = values.mean()
        summary[f"cv_{metric}_std"] = values.std()
    return summary


def model_parameters(pipeline):
    params = pipeline.named_steps["model"].get_params()
    return json.dumps({k: params[k] for k in sorted(params)}, default=str)


def search_n_jobs(estimator):
    """Parallelise the search only if the model does not do it itself."""
    return 1 if "n_jobs" in estimator.get_params() else -1


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def finish_row(row, pipeline, data):
    """Training/validation scores, best threshold and its scores."""
    X, y, _, X_val, y_val = data
    train_scores, _ = split_scores(pipeline, X, y, "train")
    val_scores, val_probability = split_scores(pipeline, X_val, y_val, "validation")

    threshold = best_f1_threshold(y_val, val_probability)
    at_threshold = classification_scores(y_val, val_probability, threshold)

    row.update(train_scores)
    row.update(val_scores)
    row["best_threshold"] = threshold
    for name in ["Accuracy", "Precision", "Recall", "F1"]:
        row[f"validation_{name}_at_best_threshold"] = at_threshold[name]
    return row


def evaluate_fixed(name, version, estimator, data, n_jobs=-1):
    """CV + refit + scores for a configuration without tuning."""
    X, y, dates, _, _ = data
    pipeline = make_pipeline(clone(estimator))

    print(f"[{name} / {version}] cross-validating ...", flush=True)
    cv = cross_validate(
        pipeline, X, y, cv=time_ordered_folds(dates),
        scoring=CV_SCORING, n_jobs=n_jobs,
    )

    start = perf_counter()
    pipeline.fit(X, y)
    fit_seconds = perf_counter() - start

    row = {"model": name, "version": version, "training_rows": len(X)}
    row.update(summarise_cv({m: cv[f"test_{m}"] for m in CV_SCORING}))
    row = finish_row(row, pipeline, data)
    row.update({
        "fit_seconds": fit_seconds,
        "tuning_seconds": 0.0,
        "n_configurations_tried": 1,
        "hyperparameters": model_parameters(pipeline),
    })
    return row


def evaluate_tuned(name, spec, data, n_iter_override=None):
    """Randomised search (time-ordered CV, ROC-AUC), refit + scores."""
    X, y, dates, _, _ = data
    pipeline = make_pipeline(clone(spec["baseline"]))
    n_iter = n_iter_override or spec["n_iter"]
    folds = time_ordered_folds(dates)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=spec["search_space"],
        n_iter=n_iter,
        scoring=CV_SCORING,
        refit="ROC_AUC",  # optimisation metric (C4)
        cv=folds,
        random_state=RANDOM_STATE,
        n_jobs=search_n_jobs(spec["baseline"]),
        verbose=1,
        error_score="raise",
    )

    print(f"[{name} / tuned] searching {n_iter} configurations ...", flush=True)
    start = perf_counter()
    search.fit(X, y)
    tuning_seconds = perf_counter() - start
    best_pipeline = search.best_estimator_

    trials = pd.DataFrame(search.cv_results_)
    keep = [c for c in trials.columns if c.startswith("param_")] + [
        "mean_test_ROC_AUC", "std_test_ROC_AUC", "mean_test_PR_AUC",
        "mean_test_F1", "mean_fit_time", "rank_test_ROC_AUC",
    ]
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    trials[keep].sort_values("rank_test_ROC_AUC").to_csv(
        TUNING_DIR / f"{name}_search_trials.csv", index=False
    )

    best_params = {
        key.removeprefix("model__"): value
        for key, value in search.best_params_.items()
    }
    with open(TUNING_DIR / f"{name}_best_params.json", "w") as file:
        json.dump(best_params, file, indent=2, default=str)

    best = search.best_index_
    fold_scores = {
        metric: [
            search.cv_results_[f"split{i}_test_{metric}"][best]
            for i in range(len(folds))
        ]
        for metric in CV_SCORING
    }

    row = {"model": name, "version": "tuned", "training_rows": len(X)}
    row.update(summarise_cv(fold_scores))
    row = finish_row(row, best_pipeline, data)
    row.update({
        "fit_seconds": search.refit_time_,
        "tuning_seconds": tuning_seconds,
        "n_configurations_tried": n_iter,
        "hyperparameters": model_parameters(best_pipeline),
    })
    print(f"[{name} / tuned] best: {best_params}", flush=True)
    return row


def run_model(name, splits, n_iter_override=None):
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
        help="Override the number of search trials (quick checks only).",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    splits = load_classification_splits()
    names = choices[1:] if args.model == "all" else [args.model]

    for name in names:
        start = perf_counter()
        run_model(name, splits, args.n_iter)
        print(f"== {name} finished in {perf_counter() - start:.0f} s\n")

    comparison = rebuild_comparison()
    columns = [
        "model", "version", "cv_ROC_AUC_mean", "cv_ROC_AUC_std",
        "validation_ROC_AUC", "validation_PR_AUC", "validation_F1",
        "best_threshold", "validation_F1_at_best_threshold",
        "train_ROC_AUC", "tuning_seconds",
    ]
    print(comparison[columns].round(3).to_string(index=False))
    print(f"\nSaved results to: {METRICS_DIR}")


if __name__ == "__main__":
    main()
