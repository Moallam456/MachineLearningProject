"""Milestone 2 classification figures for the report and the application.

Reads saved result files (trains nothing) and writes PNGs to
outputs/figures/classification/:

    baseline_vs_tuned_auc.png        validation ROC-AUC, baseline vs tuned
    leakage_experiment.png           what excluded columns / a random split add
    pca_lda_comparison.png           original vs PCA vs LDA (LogReg, KNN)
    pca_explained_variance.png       cumulative explained variance
    validation_threshold_curve.png   precision / recall / F1 vs threshold
    test_roc_pr_curves.png           ROC and precision-recall curves (test)
    test_confusion_matrix.png        deployed model at its threshold (test)
    feature_importance.png           deployed model, grouped by source column

Run after run_experiments, pca_lda_experiment, leakage_experiment and
final_model --evaluate-test:
    python -m src.evaluation.plot_classification
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.plot_regression_m2 import (
    BLUE, GREY, GRID, ORANGE, TEXT, TEXT_SECONDARY, style_axes,
)
from src.preprocessing.classification import CLASSIFICATION_CATEGORICAL_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "classification"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "classification"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"
AQUA = "#00b894"  # categorical slot 3
SERIES = [BLUE, ORANGE, AQUA]

LABELS = {
    "prior_predictor": "Prior predictor",
    "logistic_regression": "Logistic Regression",
    "gaussian_nb": "Gaussian NB",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "knn": "KNN",
    "mlp": "MLP",
    "svm": "SVM (RBF)",
}


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT)


def metadata():
    with open(ARTIFACT_DIR / "metadata.json") as file:
        return json.load(file)


def plot_baseline_vs_tuned():
    results = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    table = results[results["version"].isin(["baseline", "tuned"])].pivot(
        index="model", columns="version", values="validation_ROC_AUC"
    ).sort_values("tuned")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(table))
    h = 0.36
    ax.barh(y + h / 2, table["baseline"], h, color=GREY,
            label="Baseline (default settings)")
    ax.barh(y - h / 2, table["tuned"], h, color=BLUE, label="Tuned")
    for pos, value in zip(y - h / 2, table["tuned"]):
        ax.text(value + 0.005, pos, f"{value:.3f}", va="center",
                fontsize=8.5, color=TEXT)
    ax.axvline(0.5, color=TEXT_SECONDARY, linestyle="--", linewidth=1,
               label="Random guessing (0.5)")
    ax.set_yticks(y, [LABELS[m] for m in table.index], color=TEXT)
    ax.set_xlim(0.45, 0.88)
    ax.set_xlabel("Validation ROC-AUC (higher is better)")
    title(ax, "Validation ROC-AUC before and after tuning")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(0, -0.13), ncols=3)
    style_axes(ax, "x")
    save(fig, "baseline_vs_tuned_auc.png")


def plot_leakage():
    data = pd.read_csv(METRICS_DIR / "leakage_experiment.csv")
    labels = [
        f"{v} ({'random split' if s == 'random' else 'chronological'})"
        if s == "random" else v
        for v, s in zip(data["variant"], data["split"])
    ]
    data = data.assign(label=labels).iloc[::-1]
    colours = [BLUE if "(used)" in v else GREY for v in data["variant"]]

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(data["label"], data["ROC_AUC"], color=colours, height=0.62)
    for pos, value in enumerate(data["ROC_AUC"]):
        ax.text(value + 0.004, pos, f"{value:.3f}", va="center",
                fontsize=8.5, color=TEXT)
    ax.set_xlim(0.75, 0.97)
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_xlabel("Validation ROC-AUC (same tuned XGBoost, only inputs or split change)")
    title(ax, "Leaked columns and a random split inflate the score")
    style_axes(ax, "x")
    save(fig, "leakage_experiment.png")


def plot_pca_lda():
    data = pd.read_csv(METRICS_DIR / "pca_lda_comparison.csv")
    order = ["original", "pca_95%", "lda_1_component"]
    names = {"original": "Original features", "pca_95%": "PCA (95% variance)",
             "lda_1_component": "LDA (1 component)"}
    models = list(dict.fromkeys(data["model"]))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(models))
    w = 0.26
    for i, rep in enumerate(order):
        values = [data[(data.model == m) & (data.features == rep)]
                  ["validation_ROC_AUC"].iloc[0] for m in models]
        inputs = data[data.features == rep]["n_model_inputs"].iloc[0]
        positions = x + (i - 1) * w
        ax.bar(positions, values, w * 0.92, color=SERIES[i],
               label=f"{names[rep]}: {inputs} inputs")
        for pos, value in zip(positions, values):
            ax.text(pos, value + 0.004, f"{value:.3f}", ha="center",
                    fontsize=8, color=TEXT)
    ax.set_xticks(x, [LABELS[m] for m in models], color=TEXT)
    ax.set_ylim(0.6, 0.84)
    ax.set_ylabel("Validation ROC-AUC")
    title(ax, "Original vs PCA vs LDA features")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(0, -0.1), ncols=1)
    style_axes(ax, "y")
    save(fig, "pca_lda_comparison.png")


def plot_pca_variance():
    curve = pd.read_csv(METRICS_DIR / "pca_explained_variance.csv")
    shown = curve[curve["cumulative_explained_variance"] <= 0.9995]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(shown["component"], shown["cumulative_explained_variance"],
            color=BLUE, linewidth=2)
    offsets = {0.90: (14, -20), 0.95: (14, -3), 0.99: (0, 9)}
    for level in [0.90, 0.95, 0.99]:
        n = int(curve.loc[curve["cumulative_explained_variance"] >= level,
                          "component"].iloc[0])
        ax.scatter(n, level, s=40, color=BLUE, zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"{level:.0%}: {n} components", (n, level),
                    xytext=offsets[level], textcoords="offset points",
                    fontsize=8.5, color=TEXT,
                    ha="center" if level == 0.99 else "left")
    ax.set_xlabel(f"Number of principal components (of {len(curve)} encoded columns)")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    title(ax, "PCA on the encoded classification inputs")
    style_axes(ax, "both")
    save(fig, "pca_explained_variance.png")


def plot_threshold_curve():
    meta = metadata()
    selected = meta["selected_model"]
    chosen = meta["decision_thresholds"][selected]
    curves = pd.read_csv(METRICS_DIR / "validation_threshold_curves.csv")
    curves = curves[curves["model"] == selected]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for metric, colour in [("Precision", BLUE), ("Recall", ORANGE), ("F1", AQUA)]:
        ax.plot(curves["threshold"], curves[metric], color=colour, linewidth=2)
        end = curves.iloc[-12]
        ax.text(end["threshold"], end[metric] + 0.025, metric, color=TEXT,
                fontsize=8.5)
    ax.axvline(chosen, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.axvline(0.5, color=GRID, linestyle=":", linewidth=1)
    best = curves.loc[curves["threshold"].sub(chosen).abs().idxmin()]
    ax.text(chosen + 0.012, 1.02, f"chosen threshold {chosen:.2f}, F1 = {best['F1']:.3f}",
            fontsize=8.5, color=TEXT, va="top")
    ax.set_xlabel("Decision threshold (predict 'cancel' above it)")
    ax.set_ylabel("Score on validation")
    ax.set_ylim(0, 1.08)
    title(ax, f"{LABELS[selected]}: choosing the threshold on validation")
    style_axes(ax, "both")
    save(fig, "validation_threshold_curve.png")


def plot_roc_pr():
    path = METRICS_DIR / "final_test_curves.csv"
    if not path.exists():
        print("Skipped test curves: run final_model --evaluate-test first.")
        return
    curves = pd.read_csv(path)
    results = pd.read_csv(METRICS_DIR / "final_test_results.csv")
    results = results[results["threshold_used"] == "chosen"].set_index("model")
    finalists = metadata()["finalists"]
    base_rate = results.loc["prior_predictor", "PR_AUC"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, kind, metric in [(axes[0], "ROC", "ROC_AUC"), (axes[1], "PR", "PR_AUC")]:
        for colour, name in zip(SERIES, finalists):
            part = curves[(curves.model == name) & (curves.curve == kind)]
            ax.plot(part["x"], part["y"], color=colour, linewidth=2,
                    label=f"{LABELS[name]} ({results.loc[name, metric]:.3f})")
        if kind == "ROC":
            ax.plot([0, 1], [0, 1], color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            ax.set_xlabel("False positive rate (stays wrongly flagged)")
            ax.set_ylabel("True positive rate (cancellations caught)")
            title(ax, "ROC curve - test (area in brackets)")
        else:
            ax.axhline(base_rate, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            ax.text(0.02, base_rate - 0.06, f"share cancelled = {base_rate:.2f}",
                    fontsize=8, color=TEXT_SECONDARY)
            ax.set_xlabel("Recall (cancellations caught)")
            ax.set_ylabel("Precision (flags that were right)")
            title(ax, "Precision-recall curve - test")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        style_axes(ax, "both")
    save(fig, "test_roc_pr_curves.png")


def plot_confusion_matrix():
    path = METRICS_DIR / "final_test_results.csv"
    if not path.exists():
        return
    meta = metadata()
    selected = meta["selected_model"]
    row = pd.read_csv(path)
    row = row[(row.model == selected) & (row.threshold_used == "chosen")].iloc[0]
    matrix = np.array([[row.TN, row.FP], [row.FN, row.TP]])

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.15)
    labels = [["True negative\n(stay, predicted stay)", "False positive\n(false alarm)"],
              ["False negative\n(missed cancellation)", "True positive\n(caught)"]]
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            colour = "white" if value > matrix.max() * 0.6 else TEXT
            ax.text(j, i, f"{value:,}\n{labels[i][j]}", ha="center",
                    va="center", fontsize=8.5, color=colour)
    ax.set_xticks([0, 1], ["Predicted: stays", "Predicted: cancels"], color=TEXT)
    ax.set_yticks([0, 1], ["Actually stayed", "Actually cancelled"], color=TEXT)
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    title(ax, f"{LABELS[selected]} on test, threshold {row.threshold:.2f}")
    save(fig, "test_confusion_matrix.png")


def source_column(encoded_name):
    group, _, name = encoded_name.partition("__")
    if group == "num":
        return name
    matches = [c for c in CLASSIFICATION_CATEGORICAL_FEATURES if name.startswith(c + "_")]
    return max(matches, key=len)


def plot_feature_importance():
    selected = metadata()["selected_model"]
    pipeline = joblib.load(ARTIFACT_DIR / f"{selected}.joblib")
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        print("Skipped feature importance: model has no importances.")
        return
    names = pipeline.named_steps["preprocessor"].named_steps["columns"].get_feature_names_out()
    importance = (pd.Series(model.feature_importances_, index=names)
                  .groupby(lambda n: source_column(n)).sum().sort_values())
    importance = importance / importance.sum()
    importance.to_csv(METRICS_DIR / "feature_importance.csv", header=["importance"])

    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(importance.index, importance.values, color=BLUE, height=0.65)
    for pos, value in enumerate(importance.values):
        ax.text(value + 0.003, pos, f"{value:.1%}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, importance.max() * 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Share of importance (XGBoost gain, one-hot columns summed per source column)")
    ax.tick_params(axis="y", labelcolor=TEXT)
    title(ax, f"What drives the {LABELS[selected]} cancellation predictions")
    style_axes(ax, "x")
    save(fig, "feature_importance.png")


def main():
    plot_baseline_vs_tuned()
    plot_leakage()
    plot_pca_lda()
    plot_pca_variance()
    plot_threshold_curve()
    plot_roc_pr()
    plot_confusion_matrix()
    plot_feature_importance()


if __name__ == "__main__":
    main()
