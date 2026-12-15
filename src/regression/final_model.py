"""Final regression models: refit, save artifacts, single test evaluation.

Model selection (decision D4) was made on the validation split, before
any test result was seen:
    deployed model = tuned Random Forest (lowest validation MAE).

The three best tuned models (Random Forest, XGBoost, SVR) are refitted on
train + validation (July 2015 - April 2017) with their tuned
hyperparameters and saved, so the application can load them. Their test
results are reported side by side for transparency; the test results do
not change which model is deployed.

Usage:
    python -m src.regression.final_model                  # refit + save only
    python -m src.regression.final_model --evaluate-test  # + one test run

The test evaluation refuses to run a second time unless --force is given,
so the test set is not used repeatedly by accident.
"""

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.dummy import DummyRegressor

from src.evaluation.regression_metrics import calculate_regression_metrics
from src.preprocessing.regression import (
    M2_CATEGORICAL_FEATURES,
    M2_EXCLUDED_COLUMNS,
    M2_NUMERIC_FEATURES,
    MAX_VALID_ADR,
    load_regression_splits,
)
from src.regression.models import make_pipeline, tunable_models, tuned_estimator
from src.regression.run_experiments import limit_rows


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "regression"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "regression"
TEST_RESULTS_FILE = METRICS_DIR / "final_test_results.csv"
TEST_PREDICTIONS_FILE = METRICS_DIR / "final_test_predictions.csv"

SELECTED_MODEL = "random_forest"
FINALISTS = ["random_forest", "xgboost", "svr"]
SELECTION_RULE = "Lowest validation MAE among the tuned models (D4)."


def combine_train_validation(splits):
    """Training and validation rows together, still in date order."""
    X_train, y_train, d_train = splits["train"]
    X_val, y_val, d_val = splits["validation"]
    X = pd.concat([X_train, X_val], ignore_index=True)
    y = np.concatenate([y_train, y_val])
    dates = pd.concat([d_train, d_val], ignore_index=True)
    return X, y, dates


def single_booking_latency(pipeline, X, repeats=50):
    """Median time (ms) to predict one booking, as the application does."""
    times = []
    for i in range(repeats):
        row = X.iloc[[i % len(X)]]
        start = perf_counter()
        pipeline.predict(row)
        times.append(perf_counter() - start)
    return float(np.median(times) * 1000)


def refit_and_save(splits):
    """Refit each finalist on train + validation and save it."""
    X_all, y_all, dates_all = combine_train_validation(splits)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    fitted, info = {}, []
    for name in FINALISTS:
        max_rows = tunable_models()[name]["max_train_rows"]
        X, y, dates = limit_rows(X_all, y_all, dates_all, max_rows)

        pipeline = make_pipeline(clone(tuned_estimator(name)))
        print(f"[{name}] refitting on {len(X):,} rows ...", flush=True)
        start = perf_counter()
        pipeline.fit(X, y)
        fit_seconds = perf_counter() - start

        # The application predicts one booking at a time; starting
        # parallel workers for a single row costs more than it saves.
        model = pipeline.named_steps["model"]
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)

        artifact = ARTIFACT_DIR / f"{name}.joblib"
        joblib.dump(pipeline, artifact)

        fitted[name] = pipeline
        info.append(
            {
                "model": name,
                "selected_for_deployment": name == SELECTED_MODEL,
                "training_rows": len(X),
                "training_period": (
                    f"{dates.min().date()} to {dates.max().date()}"
                ),
                "fit_seconds": fit_seconds,
                "single_booking_latency_ms": single_booking_latency(
                    pipeline, X
                ),
                "artifact_size_MB": artifact.stat().st_size / 1e6,
                "hyperparameters": json.dumps(
                    {
                        key: value
                        for key, value in tuned_estimator(name)
                        .get_params().items()
                    },
                    default=str,
                ),
            }
        )

    # A small reference so the test results have a floor to compare to.
    reference = make_pipeline(DummyRegressor(strategy="mean")).fit(X_all, y_all)
    fitted["mean_predictor"] = reference

    info_frame = pd.DataFrame(info)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    info_frame.to_csv(METRICS_DIR / "final_models_info.csv", index=False)

    metadata = {
        "task": "ADR regression (City Hotel H2)",
        "selected_model": SELECTED_MODEL,
        "selection_rule": SELECTION_RULE,
        "finalists": FINALISTS,
        "artifacts": {
            name: f"artifacts/regression/{name}.joblib" for name in FINALISTS
        },
        "numeric_features": M2_NUMERIC_FEATURES,
        "categorical_features": M2_CATEGORICAL_FEATURES,
        "excluded_columns": M2_EXCLUDED_COLUMNS,
        "target_rules": f"0 < ADR <= {MAX_VALID_ADR}",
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
    print(
        info_frame[
            ["model", "training_rows", "fit_seconds",
             "single_booking_latency_ms", "artifact_size_MB"]
        ].round(3).to_string(index=False)
    )
    print(f"\nSaved models and metadata to: {ARTIFACT_DIR}")
    return fitted


def evaluate_on_test(fitted, splits):
    """The single test evaluation of the finalists (and the reference)."""
    X_test, y_test, dates_test = splits["test"]

    rows = []
    predictions = pd.DataFrame(
        {"arrival_date": dates_test.dt.date, "actual_ADR": y_test}
    )
    for name, pipeline in fitted.items():
        predicted = pipeline.predict(X_test)
        predictions[f"predicted_{name}"] = predicted

        metrics = calculate_regression_metrics(y_test, predicted)
        rows.append(
            {
                "model": name,
                "selected_for_deployment": name == SELECTED_MODEL,
                "test_MAE": metrics["MAE"],
                "test_MSE": metrics["MSE"],
                "test_RMSE": metrics["RMSE"],
                "test_R2": metrics["R2"],
                "mean_error": float((predicted - y_test).mean()),
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(TEST_RESULTS_FILE, index=False)
    predictions.to_csv(TEST_PREDICTIONS_FILE, index=False)

    print("\nTest set (May-August 2017), evaluated once:")
    print(results.round(3).to_string(index=False))
    print(
        "\nmean_error < 0 means the model predicts too low on average "
        "(expected: 2017 prices are higher than in the training period)."
    )
    print(f"Saved to: {TEST_RESULTS_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Run the single final evaluation on the test split.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Allow re-running the test evaluation (reproduction only).",
    )
    args = parser.parse_args()

    if args.evaluate_test and TEST_RESULTS_FILE.exists() and not args.force:
        raise SystemExit(
            f"The test set was already evaluated ({TEST_RESULTS_FILE.name} "
            "exists). Re-run with --force only to reproduce that result."
        )

    splits, _ = load_regression_splits()
    fitted = refit_and_save(splits)

    if args.evaluate_test:
        evaluate_on_test(fitted, splits)
    else:
        print(
            "\nTest set not evaluated. Run with --evaluate-test once all "
            "development decisions are final."
        )


if __name__ == "__main__":
    main()
