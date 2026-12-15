"""D3 experiment: how should the model handle the rise in prices over time?

ADR rose from about 86 (2015) to 103 (2016) to 118 (2017), and the
splits are chronological, so validation and test prices are higher than
anything seen in training. Three approaches are compared:

    A  no time information (the approach used by all final models)
    B  add a numeric time index (months since July 2015) as an input
    C  remove a log-linear price trend from the target before training
       and add it back after predicting (trend fitted on training only)

Each approach is run with two tuned model families, Ridge (linear) and
Random Forest (tree-based), trained on the training split and scored on
the validation split. The test split is not used.

Usage:
    python -m src.regression.trend_experiment
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.regression_metrics import calculate_regression_metrics
from src.preprocessing.regression import (
    M2_FEATURES,
    build_m2_preprocessor,
    load_regression_splits,
)
from src.regression.models import tuned_estimator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = (
    PROJECT_ROOT / "outputs" / "metrics" / "regression" / "trend_experiment.csv"
)
MODELS = ["ridge", "random_forest"]


def time_index(dates):
    """Months since July 2015 (July 2015 = 0), with the day as a fraction."""
    dates = pd.to_datetime(dates)
    return (
        (dates.dt.year - 2015) * 12
        + (dates.dt.month - 7)
        + (dates.dt.day - 1) / 31
    ).to_numpy(dtype=float)


def with_time_index(X, dates):
    X = X.copy()
    X["TimeIndex"] = time_index(dates)
    return X


def pipeline_with_time_index(estimator):
    """Usual preprocessing plus a scaled TimeIndex column (approach B)."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("booking", build_m2_preprocessor(), M2_FEATURES),
            ("time", StandardScaler(), ["TimeIndex"]),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def plain_pipeline(estimator):
    return Pipeline(
        [("preprocessor", build_m2_preprocessor()), ("model", estimator)]
    )


def main():
    splits, _ = load_regression_splits()
    X_train, y_train, dates_train = splits["train"]
    X_val, y_val, dates_val = splits["validation"]

    t_train = time_index(dates_train)
    t_val = time_index(dates_val)

    # Approach C: log(ADR) = a + b * t, fitted on training data only.
    slope, _ = np.polyfit(t_train, np.log(y_train), deg=1)
    trend_train = np.exp(slope * t_train)
    trend_val = np.exp(slope * t_val)
    monthly_growth = np.exp(slope) - 1
    print(f"Trend fitted on training data: {monthly_growth:.2%} per month")

    rows = []
    for name in MODELS:
        estimator = tuned_estimator(name)

        approaches = {
            "A_no_time_information": (
                plain_pipeline(clone(estimator)),
                X_train, y_train, X_val, None,
            ),
            "B_time_index_feature": (
                pipeline_with_time_index(clone(estimator)),
                with_time_index(X_train, dates_train), y_train,
                with_time_index(X_val, dates_val), None,
            ),
            "C_detrended_target": (
                plain_pipeline(clone(estimator)),
                X_train, y_train / trend_train, X_val, trend_val,
            ),
        }

        for approach, (pipeline, Xt, yt, Xv, rescale) in approaches.items():
            print(f"[{name}] {approach} ...", flush=True)
            pipeline.fit(Xt, yt)
            predictions = pipeline.predict(Xv)
            if rescale is not None:
                predictions = predictions * rescale

            metrics = calculate_regression_metrics(y_val, predictions)
            rows.append(
                {
                    "model": name,
                    "approach": approach,
                    "validation_MAE": metrics["MAE"],
                    "validation_RMSE": metrics["RMSE"],
                    "validation_R2": metrics["R2"],
                    "mean_prediction": predictions.mean(),
                    "mean_actual": y_val.mean(),
                    "mean_error": (predictions - y_val).mean(),
                }
            )

    results = pd.DataFrame(rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print()
    print(results.round(3).to_string(index=False))
    print(
        "\nmean_error > 0: predictions too high on average; "
        "< 0: too low."
    )
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
