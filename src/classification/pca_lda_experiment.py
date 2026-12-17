"""PCA and LDA experiment for the classification task.

1. Explained variance of PCA on the encoded training inputs (163 columns).
2. For tuned Logistic Regression and tuned KNN, compare three input
   representations:
       original   - the 163 encoded columns
       PCA 95%    - principal components keeping 95% of the variance
                    (unsupervised: ignores the labels)
       LDA        - one linear discriminant (supervised: uses the labels;
                    two classes allow at most 2 - 1 = 1 component)
   PCA and LDA sit inside the pipeline, so in every CV fold they are
   fitted on that fold's training rows only. The test split is not used.

Usage:
    python -m src.classification.pca_lda_experiment
"""

import os

os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_validate

from src.classification.models import make_pipeline, time_ordered_folds, tuned_estimator
from src.classification.run_experiments import best_f1_threshold, classification_scores
from src.preprocessing.classification import (
    build_classification_preprocessor,
    load_classification_splits,
)
from src.preprocessing.regression import RANDOM_STATE


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "classification"

MODELS = ["logistic_regression", "knn"]
REPRESENTATIONS = {
    "original": None,
    "pca_95%": ("pca", 0.95),
    "lda_1_component": ("lda", None),
}
VARIANCE_LEVELS = [0.80, 0.90, 0.95, 0.99]


def explained_variance(X_train):
    encoded = build_classification_preprocessor().fit_transform(X_train)
    ratio = PCA(random_state=RANDOM_STATE).fit(encoded).explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    curve = pd.DataFrame({
        "component": np.arange(1, len(ratio) + 1),
        "explained_variance_ratio": ratio,
        "cumulative_explained_variance": cumulative,
    })
    needed = {
        level: int(np.searchsorted(cumulative, level) + 1)
        for level in VARIANCE_LEVELS
    }
    return curve, needed, encoded.shape[1]


def n_model_inputs(pipeline, n_columns):
    steps = pipeline.named_steps["preprocessor"].named_steps
    if "pca" in steps:
        return int(steps["pca"].n_components_)
    if "lda" in steps:
        return 1
    return n_columns


def main():
    warnings.filterwarnings("ignore")
    splits = load_classification_splits()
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
        for label, reduction in REPRESENTATIONS.items():
            print(f"[{name}] {label} ...", flush=True)
            pipeline = make_pipeline(clone(tuned_estimator(name)), reduction)
            cv = cross_validate(
                pipeline, X_train, y_train, cv=folds, scoring="roc_auc"
            )

            start = perf_counter()
            pipeline.fit(X_train, y_train)
            fit_seconds = perf_counter() - start

            start = perf_counter()
            probability = pipeline.predict_proba(X_val)[:, 1]
            predict_seconds = perf_counter() - start

            threshold = best_f1_threshold(y_val, probability)
            scores = classification_scores(y_val, probability, threshold)
            rows.append({
                "model": name,
                "features": label,
                "n_model_inputs": n_model_inputs(pipeline, n_columns),
                "cv_ROC_AUC_mean": cv["test_score"].mean(),
                "cv_ROC_AUC_std": cv["test_score"].std(),
                "validation_ROC_AUC": scores["ROC_AUC"],
                "validation_PR_AUC": scores["PR_AUC"],
                "best_threshold": threshold,
                "validation_F1_at_best_threshold": scores["F1"],
                "fit_seconds": fit_seconds,
                "validation_predict_seconds": predict_seconds,
            })

    results = pd.DataFrame(rows)
    results.to_csv(METRICS_DIR / "pca_lda_comparison.csv", index=False)
    print()
    print(results.round(3).to_string(index=False))
    print(f"\nSaved to: {METRICS_DIR}")


if __name__ == "__main__":
    main()
