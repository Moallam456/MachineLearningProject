"""PCA experiment for the regression task.

1. Explained variance: PCA is fitted on the preprocessed training inputs
   (219 columns after scaling and one-hot encoding); the cumulative
   explained variance curve is saved for the report.
2. With vs without PCA: the tuned Ridge and tuned KNN models are
   compared on the original encoded features and on PCA components
   keeping 90%, 95% and 99% of the variance. The 95% setting is the main
   choice; 90% and 99% show how sensitive the result is to that choice.

PCA sits inside the pipeline, so in every cross-validation fold it is
fitted on that fold's training rows only. The test split is not used.

Usage:
    python -m src.regression.pca_experiment
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_validate

from src.evaluation.regression_metrics import calculate_regression_metrics
from src.preprocessing.regression import (
    RANDOM_STATE,
    build_m2_preprocessor,
    load_regression_splits,
)
from src.regression.models import (
    make_pipeline,
    time_ordered_folds,
    tuned_estimator,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "regression"

MODELS = ["ridge", "knn"]
PCA_SETTINGS = [None, 0.90, 0.95, 0.99]  # None = original features
VARIANCE_LEVELS = [0.80, 0.90, 0.95, 0.99]


def explained_variance(X_train):
    """Fit PCA with all components on the encoded training inputs."""
    encoded = build_m2_preprocessor().fit_transform(X_train)
    pca = PCA(random_state=RANDOM_STATE).fit(encoded)

    ratio = pca.explained_variance_ratio_
    curve = pd.DataFrame(
        {
            "component": np.arange(1, len(ratio) + 1),
            "explained_variance_ratio": ratio,
            "cumulative_explained_variance": np.cumsum(ratio),
        }
    )
    needed = {
        level: int(np.searchsorted(np.cumsum(ratio), level) + 1)
        for level in VARIANCE_LEVELS
    }
    return curve, needed, encoded.shape[1]


def main():
    splits, _ = load_regression_splits()
    X_train, y_train, dates_train = splits["train"]
    X_val, y_val, _ = splits["validation"]

    curve, needed, n_columns = explained_variance(X_train)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    curve.to_csv(METRICS_DIR / "pca_explained_variance.csv", index=False)

    print(f"Encoded training columns: {n_columns}")
    for level, components in needed.items():
        print(f"  {level:.0%} of variance needs {components} components")

    folds = time_ordered_folds(dates_train)
    rows = []

    for name in MODELS:
        for setting in PCA_SETTINGS:
            label = "original" if setting is None else f"pca_{setting:.0%}"
            print(f"[{name}] {label} ...", flush=True)

            pipeline = make_pipeline(clone(tuned_estimator(name)), setting)
            cv = cross_validate(
                pipeline, X_train, y_train, cv=folds,
                scoring="neg_mean_absolute_error",
            )

            start = perf_counter()
            pipeline.fit(X_train, y_train)
            fit_seconds = perf_counter() - start

            start = perf_counter()
            predictions = pipeline.predict(X_val)
            predict_seconds = perf_counter() - start

            n_inputs = (
                pipeline.named_steps["preprocessor"]
                .named_steps["pca"].n_components_
                if setting is not None else n_columns
            )
            metrics = calculate_regression_metrics(y_val, predictions)
            rows.append(
                {
                    "model": name,
                    "features": label,
                    "n_model_inputs": n_inputs,
                    "cv_MAE_mean": -cv["test_score"].mean(),
                    "cv_MAE_std": cv["test_score"].std(),
                    "validation_MAE": metrics["MAE"],
                    "validation_RMSE": metrics["RMSE"],
                    "validation_R2": metrics["R2"],
                    "fit_seconds": fit_seconds,
                    "validation_predict_seconds": predict_seconds,
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(METRICS_DIR / "pca_comparison.csv", index=False)

    print()
    print(results.round(3).to_string(index=False))
    print(f"\nSaved to: {METRICS_DIR}")


if __name__ == "__main__":
    main()
