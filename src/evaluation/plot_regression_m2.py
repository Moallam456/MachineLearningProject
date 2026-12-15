"""Milestone 2 regression figures for the report and the application.

Reads the saved result files (it trains nothing) and writes PNG figures to
outputs/figures/regression/:

    baseline_vs_tuned_mae.png      validation MAE, baseline vs tuned
    test_predicted_vs_actual.png   deployed model on the test split
    test_monthly_level.png         mean actual vs predicted ADR per month
    pca_explained_variance.png     cumulative explained variance
    feature_importance.png         deployed model, grouped by source column

Run after run_experiments, pca_experiment and final_model --evaluate-test:
    python -m src.evaluation.plot_regression_m2

The Milestone 1 figures stay in plot_regression_results.py.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.regression import M2_CATEGORICAL_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "regression"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "regression"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "regression"

# Colours: one fixed role each (validated reference palette, light mode).
BLUE = "#257de0"     # main series / tuned / deployed model
ORANGE = "#f47230"   # second series / predicted
GREY = "#b4b4b4"     # baseline, de-emphasised
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

MODEL_LABELS = {
    "ridge": "Ridge",
    "knn": "KNN",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "svr": "SVR (RBF)",
    "mean_predictor": "Mean predictor",
    "linear_regression": "Linear regression",
}


def style_axes(ax, grid_axis="x"):
    """Quiet axes: light grid behind the data, no top/right frame."""
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")


def plot_baseline_vs_tuned():
    results = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    tunable = results[results["version"].isin(["baseline", "tuned"])]
    table = tunable.pivot(
        index="model", columns="version", values="validation_MAE"
    ).sort_values("tuned", ascending=False)

    linear = results.loc[
        results["model"] == "linear_regression", "validation_MAE"
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(table))
    height = 0.36
    ax.barh(y + height / 2, table["baseline"], height, color=GREY,
            label="Baseline (default settings)")
    ax.barh(y - height / 2, table["tuned"], height, color=BLUE,
            label="Tuned")

    for position, value in zip(y - height / 2, table["tuned"]):
        ax.text(value + 0.15, position, f"{value:.2f}", va="center",
                fontsize=8.5, color=TEXT)

    if not linear.empty:
        ax.axvline(linear.iloc[0], color=TEXT_SECONDARY, linestyle="--",
                   linewidth=1)
        ax.text(linear.iloc[0] + 0.1, len(table) - 0.45,
                "Linear regression\n(reference)", fontsize=8,
                color=TEXT_SECONDARY, va="top")

    ax.set_yticks(y, [MODEL_LABELS[m] for m in table.index], color=TEXT)
    ax.set_xlabel("Validation MAE (ADR units, lower is better)")
    ax.set_xlim(0, table.max().max() * 1.12)
    ax.set_title("Validation MAE before and after tuning",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(0, -0.13), ncols=2)
    style_axes(ax, "x")
    save(fig, "baseline_vs_tuned_mae.png")


def load_test_predictions():
    path = METRICS_DIR / "final_test_predictions.csv"
    if not path.exists():
        print("Skipped test figures: run final_model --evaluate-test first.")
        return None, None
    with open(ARTIFACT_DIR / "metadata.json") as file:
        selected = json.load(file)["selected_model"]
    return pd.read_csv(path, parse_dates=["arrival_date"]), selected


def plot_predicted_vs_actual(predictions, selected):
    actual = predictions["actual_ADR"]
    predicted = predictions[f"predicted_{selected}"]
    limit = np.percentile(np.r_[actual, predicted], 99.5)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    hexes = ax.hexbin(actual, predicted, gridsize=55, cmap="Blues",
                      mincnt=1, extent=(0, limit, 0, limit), bins="log")
    ax.plot([0, limit], [0, limit], color=TEXT_SECONDARY, linestyle="--",
            linewidth=1)
    ax.text(limit * 0.97, limit * 0.93, "perfect prediction",
            fontsize=8, color=TEXT_SECONDARY, ha="right", rotation=45,
            rotation_mode="anchor")

    colorbar = fig.colorbar(hexes, ax=ax, shrink=0.8)
    colorbar.set_label("Bookings (log scale)", color=TEXT_SECONDARY,
                       fontsize=8.5)
    colorbar.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")
    ax.set_title(
        f"{MODEL_LABELS[selected]} on the test split (May-Aug 2017)",
        loc="left", fontsize=11, color=TEXT,
    )
    style_axes(ax, "both")
    save(fig, "test_predicted_vs_actual.png")


def plot_monthly_level(predictions, selected):
    monthly = (
        predictions.assign(
            month=predictions["arrival_date"].dt.strftime("%b %Y")
        )
        .groupby("month", sort=False)[["actual_ADR", f"predicted_{selected}"]]
        .mean()
    )

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(monthly))
    width = 0.36
    series = [
        ("actual_ADR", "Actual mean ADR", BLUE, -width / 2),
        (f"predicted_{selected}", f"Predicted ({MODEL_LABELS[selected]})",
         ORANGE, width / 2),
    ]
    for column, label, colour, offset in series:
        ax.bar(x + offset, monthly[column], width, color=colour, label=label)
        for position, value in zip(x + offset, monthly[column]):
            ax.text(position, value + 1.5, f"{value:.0f}", ha="center",
                    fontsize=8.5, color=TEXT)

    ax.set_xticks(x, monthly.index, color=TEXT)
    ax.set_ylabel("Mean ADR")
    ax.set_ylim(0, monthly.max().max() * 1.15)
    ax.set_title("Test months: predictions sit below the 2017 price level",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncols=2)
    style_axes(ax, "y")
    save(fig, "test_monthly_level.png")


def plot_pca_variance():
    curve = pd.read_csv(METRICS_DIR / "pca_explained_variance.csv")
    shown = curve[curve["cumulative_explained_variance"] <= 0.9995]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(shown["component"], shown["cumulative_explained_variance"],
            color=BLUE, linewidth=2)

    label_offsets = {0.90: (14, -20), 0.95: (14, -3), 0.99: (0, 9)}
    for level in [0.90, 0.95, 0.99]:
        components = int(
            curve.loc[curve["cumulative_explained_variance"] >= level,
                      "component"].iloc[0]
        )
        ax.scatter(components, level, s=40, color=BLUE, zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"{level:.0%}: {components} components",
                    (components, level), xytext=label_offsets[level],
                    textcoords="offset points", fontsize=8.5, color=TEXT,
                    ha="center" if level == 0.99 else "left")

    ax.set_xlabel("Number of principal components (of 219 encoded columns)")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(xmax=1, decimals=0)
    )
    ax.set_title("PCA on the encoded training inputs", loc="left",
                 fontsize=11, color=TEXT)
    style_axes(ax, "both")
    save(fig, "pca_explained_variance.png")


def source_column(encoded_name):
    """Map an encoded column name back to its source column."""
    group, _, name = encoded_name.partition("__")
    if group == "num":
        return name
    matches = [c for c in M2_CATEGORICAL_FEATURES if name.startswith(c + "_")]
    return max(matches, key=len)


def plot_feature_importance():
    with open(ARTIFACT_DIR / "metadata.json") as file:
        selected = json.load(file)["selected_model"]
    pipeline = joblib.load(ARTIFACT_DIR / f"{selected}.joblib")
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        print("Skipped feature importance: model has no importances.")
        return

    names = (
        pipeline.named_steps["preprocessor"]
        .named_steps["columns"].get_feature_names_out()
    )
    importance = (
        pd.Series(model.feature_importances_, index=names)
        .groupby(lambda name: source_column(name)).sum()
        .sort_values()
    )
    importance.to_csv(METRICS_DIR / "feature_importance.csv",
                      header=["importance"])

    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.barh(importance.index, importance.values, color=BLUE, height=0.65)
    for position, value in enumerate(importance.values):
        ax.text(value + 0.003, position, f"{value:.1%}", va="center",
                fontsize=8, color=TEXT)
    ax.set_xlabel("Share of total impurity reduction "
                  "(one-hot columns summed per source column)")
    ax.set_xlim(0, importance.max() * 1.15)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(xmax=1, decimals=0)
    )
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_title(f"What drives the {MODEL_LABELS[selected]} predictions",
                 loc="left", fontsize=11, color=TEXT)
    style_axes(ax, "x")
    save(fig, "feature_importance.png")


def main():
    plot_baseline_vs_tuned()
    plot_pca_variance()
    plot_feature_importance()

    predictions, selected = load_test_predictions()
    if predictions is not None:
        plot_predicted_vs_actual(predictions, selected)
        plot_monthly_level(predictions, selected)


if __name__ == "__main__":
    main()
