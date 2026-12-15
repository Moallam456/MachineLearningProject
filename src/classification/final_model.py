"""Final classification models: thresholds, refit, artifacts, one test run.

Selection rule (decision C4, fixed before any test result):
    deployed model = tuned model with the highest validation ROC-AUC.
    finalists      = the three tuned models with the highest validation
                     ROC-AUC; all three are saved and evaluated once on test.

Decision threshold (C4): for each finalist, the threshold that maximised F1
on the validation split, found with the model trained on the training split
only (stored by run_experiments.py). The threshold is kept when the model is
refitted on train + validation.

Usage:
    python -m src.classification.final_model                  # refit + save
    python -m src.classification.final_model --evaluate-test  # + one test run
"""

import os

os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import argparse
import json
import platform
import warnings
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve, roc_curve

from src.classification.models import make_pipeline, tunable_models, tuned_estimator
from src.classification.run_experiments import (
    THRESHOLDS,
    classification_scores,
)
from src.preprocessing.classification import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_EXCLUDED_COLUMNS,
    CLASSIFICATION_NUMERIC_FEATURES,
    load_classification_splits,
)
from src.regression.final_model import combine_train_validation, single_booking_latency
from src.regression.run_experiments import limit_rows


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "classification"
TEST_RESULTS_FILE = METRICS_DIR / "final_test_results.csv"
TEST_PREDICTIONS_FILE = METRICS_DIR / "final_test_predictions.csv"

N_FINALISTS = 3
SELECTION_RULE = "Highest validation ROC-AUC among the tuned models (C4)."
THRESHOLD_RULE = (
    "Threshold maximising F1 on the validation split, model trained on the "
    "training split only (C4)."
)


def select_finalists():
    """Rank the tuned models by validation ROC-AUC (from run_experiments)."""
    comparison = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    tuned = comparison[comparison["version"] == "tuned"].sort_values(
        "validation_ROC_AUC", ascending=False
    )
    finalists = tuned.head(N_FINALISTS)
    thresholds = dict(zip(finalists["model"], finalists["best_threshold"]))
    ranking = tuned[["model", "validation_ROC_AUC"]].reset_index(drop=True)
    return list(finalists["model"]), {k: float(v) for k, v in thresholds.items()}, ranking


def validation_threshold_curves(finalists, splits):
    """Precision / recall / F1 for every threshold on validation (for plots).

    Uses models trained on the training split only, exactly as when the
    thresholds were chosen.
    """
    X_train, y_train, dates_train = splits["train"]
    X_val, y_val, _ = splits["validation"]
    rows = []
    for name in finalists:
        X, y, _ = limit_rows(
            X_train, y_train, dates_train, tunable_models()[name]["max_train_rows"]
        )
        probability = make_pipeline(clone(tuned_estimator(name))).fit(X, y) \
            .predict_proba(X_val)[:, 1]
        for threshold in THRESHOLDS:
            scores = classification_scores(y_val, probability, threshold)
            rows.append({
                "model": name, "threshold": threshold,
                "Precision": scores["Precision"], "Recall": scores["Recall"],
                "F1": scores["F1"], "Accuracy": scores["Accuracy"],
            })
    curves = pd.DataFrame(rows)
    curves.to_csv(METRICS_DIR / "validation_threshold_curves.csv", index=False)
    return curves


def refit_and_save(splits, finalists, thresholds, ranking):
    X_all, y_all, dates_all = combine_train_validation(splits)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    selected = finalists[0]

    fitted, info = {}, []
    for name in finalists:
        X, y, dates = limit_rows(
            X_all, y_all, dates_all, tunable_models()[name]["max_train_rows"]
        )
        pipeline = make_pipeline(clone(tuned_estimator(name)))
        print(f"[{name}] refitting on {len(X):,} rows ...", flush=True)
        start = perf_counter()
        pipeline.fit(X, y)
        fit_seconds = perf_counter() - start

        model = pipeline.named_steps["model"]
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)  # the app predicts one booking at a time

        artifact = ARTIFACT_DIR / f"{name}.joblib"
        joblib.dump(pipeline, artifact)
        fitted[name] = pipeline
        info.append({
            "model": name,
            "selected_for_deployment": name == selected,
            "decision_threshold": thresholds[name],
            "training_rows": len(X),
            "training_period": f"{dates.min().date()} to {dates.max().date()}",
            "fit_seconds": fit_seconds,
            "single_booking_latency_ms": single_booking_latency(pipeline, X),
            "artifact_size_MB": artifact.stat().st_size / 1e6,
        })

    reference = make_pipeline(DummyClassifier(strategy="prior")).fit(X_all, y_all)
    fitted["prior_predictor"] = reference

    info_frame = pd.DataFrame(info)
    info_frame.to_csv(METRICS_DIR / "final_models_info.csv", index=False)

    metadata = {
        "task": "IsCanceled classification (City Hotel H2)",
        "selected_model": selected,
        "selection_rule": SELECTION_RULE,
        "validation_ranking": ranking.to_dict("records"),
        "finalists": finalists,
        "decision_thresholds": thresholds,
        "threshold_rule": THRESHOLD_RULE,
        "artifacts": {n: f"artifacts/classification/{n}.joblib" for n in finalists},
        "numeric_features": CLASSIFICATION_NUMERIC_FEATURES,
        "categorical_features": CLASSIFICATION_CATEGORICAL_FEATURES,
        "excluded_columns": CLASSIFICATION_EXCLUDED_COLUMNS,
        "trained_on": "train + validation (2015-07-01 to 2017-04-30)",
        "created": datetime.now().isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    with open(ARTIFACT_DIR / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print()
    print(info_frame[["model", "decision_threshold", "training_rows", "fit_seconds",
                      "single_booking_latency_ms", "artifact_size_MB"]]
          .round(3).to_string(index=False))
    print(f"\nSaved models and metadata to: {ARTIFACT_DIR}")
    return fitted


def evaluate_on_test(fitted, thresholds, splits):
    X_test, y_test, dates_test = splits["test"]
    selected = next(iter(thresholds))

    rows, curves = [], []
    predictions = pd.DataFrame({"arrival_date": dates_test.dt.date,
                                "actual_IsCanceled": y_test})
    for name, pipeline in fitted.items():
        probability = pipeline.predict_proba(X_test)[:, 1]
        predictions[f"probability_{name}"] = probability
        threshold = thresholds.get(name, 0.5)
        for label, t in [("chosen", threshold), ("0.5", 0.5)]:
            scores = classification_scores(y_test, probability, t)
            rows.append({"model": name, "selected_for_deployment": name == selected,
                         "threshold_used": label, "threshold": t, **scores})
        fpr, tpr, _ = roc_curve(y_test, probability)
        precision, recall, _ = precision_recall_curve(y_test, probability)
        curves.append(pd.DataFrame({"model": name, "curve": "ROC", "x": fpr, "y": tpr}))
        curves.append(pd.DataFrame({"model": name, "curve": "PR", "x": recall, "y": precision}))

    results = pd.DataFrame(rows)
    results.to_csv(TEST_RESULTS_FILE, index=False)
    predictions.to_csv(TEST_PREDICTIONS_FILE, index=False)
    pd.concat(curves).to_csv(METRICS_DIR / "final_test_curves.csv", index=False)

    shown = results[results["threshold_used"] == "chosen"]
    print("\nTest set (May-August 2017), evaluated once, at each model's chosen threshold:")
    print(shown.drop(columns=["selected_for_deployment", "threshold_used"])
          .round(3).to_string(index=False))
    print(f"\nSaved to: {TEST_RESULTS_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Run the single final evaluation on the test split.")
    parser.add_argument("--force", action="store_true",
                        help="Allow re-running the test evaluation (reproduction only).")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    if args.evaluate_test and TEST_RESULTS_FILE.exists() and not args.force:
        raise SystemExit(
            f"The test set was already evaluated ({TEST_RESULTS_FILE.name} exists). "
            "Re-run with --force only to reproduce that result."
        )

    finalists, thresholds, ranking = select_finalists()
    print("Validation ranking (tuned models):")
    print(ranking.round(3).to_string(index=False))
    print(f"\nDeployed: {finalists[0]}; finalists: {', '.join(finalists)}")
    print("Thresholds chosen on validation:", thresholds, "\n")

    splits = load_classification_splits()
    validation_threshold_curves(finalists, splits)
    fitted = refit_and_save(splits, finalists, thresholds, ranking)

    if args.evaluate_test:
        evaluate_on_test(fitted, thresholds, splits)
    else:
        print("\nTest set not evaluated. Run with --evaluate-test once all "
              "development decisions are final.")


if __name__ == "__main__":
    main()
