"""Milestone 2 Gaussian Mixture Model (GMM) baseline and hyperparameter tuning.

Track B of the clustering task. Uses the exact same leakage-safe rows,
43-feature preprocessing, and fixed 10,000-row Silhouette sample as the
K-Means experiment, so the results are directly comparable.

Run from the repository root:
    python -m src.clustering.gmm_experiment

Outputs:
    outputs/metrics/clustering/gmm_sweep.csv      all 36 tuning runs (BIC, AIC, metrics)
    outputs/metrics/clustering/gmm_metrics.json   baseline vs tuned (shared JSON contract)
    outputs/metrics/clustering/model_comparison.csv  rebuilt to include GMM
    outputs/figures/clustering/gmm_bic_aic.png    BIC/AIC curves per covariance type
    artifacts/clustering/gmm_baseline.joblib      fitted preprocessor + GMM (git-ignored)
    artifacts/clustering/gmm_tuned.joblib         fitted preprocessor + GMM (git-ignored)

This script does not change the deployed model (clustering_model.joblib) or
artifacts/clustering/metadata.json; that decision is made later in
src/clustering/compare_and_profile.py.
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.clustering.kmeans_experiment import (  # noqa: E402
    evaluate_clustering,
    rebuild_model_comparison,
)
from src.preprocessing.clustering import (  # noqa: E402
    RANDOM_STATE,
    build_clustering_preprocessor,
    get_silhouette_sample_indices,
    load_clustering_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "clustering"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "clustering"

# Baseline: the untuned configuration from the Track B handover.
BASELINE_PARAMS = {"n_components": 3, "covariance_type": "full"}

# Search space: 9 component counts x 4 covariance types = 36 runs.
N_COMPONENTS_RANGE = list(range(2, 11))
COVARIANCE_TYPES = ["full", "tied", "diag", "spherical"]

# Fixed for every tuning run. Several EM restarts reduce the chance of a poor
# local optimum. reg_covar starts at the scikit-learn default (same as the
# baseline, so BIC values are comparable); if a fit fails because a covariance
# matrix becomes singular (near-constant one-hot columns), it is retried once
# with the stronger fallback value and the value used is logged.
TUNING_N_INIT = 3
TUNING_MAX_ITER = 300
DEFAULT_REG_COVAR = 1e-6
FALLBACK_REG_COVAR = 1e-5

# Same rule as K-Means: no cluster may hold fewer than 3% of bookings.
MIN_CLUSTER_SHARE_PCT = 3.0

SELECTION_CRITERION = (
    "Among converged runs with min_cluster_pct >= 3.0%, choose the lowest BIC "
    "(Bayesian Information Criterion, computed on all 53,042 rows). AIC is "
    "logged for reference only. No supervised labels are used."
)


def fit_gmm(X_prepared, params):
    """Fit one GaussianMixture and return (model, labels, fit_time, warning_text)."""
    model = GaussianMixture(random_state=RANDOM_STATE, **params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        model.fit(X_prepared)
        fit_time = time.perf_counter() - t0
    labels = model.predict(X_prepared)
    warning_text = "; ".join(str(w.message) for w in caught)
    return model, labels, fit_time, warning_text


def fit_gmm_with_fallback(X_prepared, params):
    """Fit with the default reg_covar; retry once with the fallback if it fails."""
    try:
        return (*fit_gmm(X_prepared, {**params, "reg_covar": DEFAULT_REG_COVAR}),
                DEFAULT_REG_COVAR)
    except (ValueError, np.linalg.LinAlgError):
        return (*fit_gmm(X_prepared, {**params, "reg_covar": FALLBACK_REG_COVAR}),
                FALLBACK_REG_COVAR)


def score_gmm(model, X_prepared, labels, sample_idx):
    """Combine the shared clustering metrics with GMM-specific fit statistics."""
    metrics = evaluate_clustering(X_prepared, labels, sample_idx)
    # Average confidence of each booking's most likely component (soft assignment).
    max_proba = model.predict_proba(X_prepared).max(axis=1)
    metrics.update(
        {
            "bic": float(model.bic(X_prepared)),
            "aic": float(model.aic(X_prepared)),
            "avg_log_likelihood": float(model.score(X_prepared)),
            "mean_max_proba": float(max_proba.mean()),
            "converged": bool(model.converged_),
            "n_iter": int(model.n_iter_),
        }
    )
    return metrics


def select_best_gmm(sweep_df):
    """Lowest BIC among converged runs that pass the minimum cluster share rule."""
    eligible = sweep_df[
        sweep_df["converged"]
        & (sweep_df["status"] == "ok")
        & (sweep_df["min_cluster_pct"] >= MIN_CLUSTER_SHARE_PCT)
    ]
    if eligible.empty:
        raise RuntimeError(
            "No GMM configuration converged with every cluster >= "
            f"{MIN_CLUSTER_SHARE_PCT}% of bookings."
        )
    best_row = eligible.sort_values("bic").iloc[0]

    scored = sweep_df.copy()
    scored["eligible"] = scored.index.isin(eligible.index)
    scored["selected"] = scored.index == best_row.name
    return best_row, scored


def plot_bic_aic(sweep_df, best_row, output_path):
    """Plot BIC and AIC against n_components, one line per covariance type."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ok = sweep_df[sweep_df["status"] == "ok"]

    for ax, criterion, title in [
        (axes[0], "bic", "BIC (selection metric, lower is better)"),
        (axes[1], "aic", "AIC (reference only, lower is better)"),
    ]:
        for cov_type in COVARIANCE_TYPES:
            curve = ok[ok["covariance_type"] == cov_type].sort_values("n_components")
            line = ax.plot(
                curve["n_components"],
                curve[criterion],
                marker="o",
                label=cov_type,
            )[0]
            # Hollow markers show runs that fail the 3% minimum cluster share rule.
            small = curve[curve["min_cluster_pct"] < MIN_CLUSTER_SHARE_PCT]
            ax.scatter(
                small["n_components"],
                small[criterion],
                s=90,
                facecolors="white",
                edgecolors=line.get_color(),
                zorder=3,
            )
        ax.scatter(
            [best_row["n_components"]],
            [best_row[criterion]],
            s=260,
            marker="*",
            color="black",
            zorder=4,
            label=(
                f"selected: {best_row['covariance_type']}, "
                f"k={int(best_row['n_components'])}"
            ),
        )
        ax.set_title(title)
        ax.set_xlabel("n_components")
        ax.set_ylabel(criterion.upper())
        ax.set_xticks(N_COMPONENTS_RANGE)
        ax.grid(alpha=0.3)

    axes[0].legend(
        title="covariance_type", fontsize=8, ncol=3,
        loc="upper right", bbox_to_anchor=(1.0, 0.87),
    )
    fig.suptitle(
        "GMM tuning sweep (hollow markers: a cluster holds < 3% of bookings)"
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def contract_entry(params, metrics, fit_time):
    """Format one baseline/tuned block for the shared metrics JSON contract."""
    return {
        "params": params,
        "silhouette_10k": round(metrics["silhouette_10k"], 4),
        "davies_bouldin": round(metrics["davies_bouldin"], 4),
        "calinski_harabasz": round(metrics["calinski_harabasz"], 2),
        "min_cluster_pct": round(metrics["min_cluster_pct"], 2),
        "fit_time_seconds": round(fit_time, 3),
        "bic": round(metrics["bic"], 2),
        "aic": round(metrics["aic"], 2),
        "mean_max_proba": round(metrics["mean_max_proba"], 4),
        "n_clusters_found": metrics["n_clusters_found"],
    }


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, _ = load_clustering_data()
    preprocessor = build_clustering_preprocessor()
    X_prepared = preprocessor.fit_transform(X_raw)
    sample_idx = get_silhouette_sample_indices(len(X_prepared), random_state=RANDOM_STATE)
    print(f"Prepared matrix: {X_prepared.shape} (rows x encoded features)")

    # 1. Baseline GMM (scikit-learn defaults apart from the handover settings)
    baseline_model, baseline_labels, baseline_time, baseline_warn = fit_gmm(
        X_prepared, BASELINE_PARAMS
    )
    baseline_metrics = score_gmm(baseline_model, X_prepared, baseline_labels, sample_idx)
    if baseline_warn:
        print(f"Baseline warning: {baseline_warn}")
    print(
        "\nBaseline GMM (n_components=3, covariance_type='full'):\n"
        f"  BIC={baseline_metrics['bic']:.0f}, "
        f"silhouette_10k={baseline_metrics['silhouette_10k']:.4f}, "
        f"davies_bouldin={baseline_metrics['davies_bouldin']:.4f}, "
        f"calinski_harabasz={baseline_metrics['calinski_harabasz']:.2f}, "
        f"min_cluster_pct={baseline_metrics['min_cluster_pct']:.2f}%"
    )

    # 2. Tuning sweep: n_components 2..10 x covariance_type (36 runs)
    print(f"\nTuning sweep ({len(N_COMPONENTS_RANGE) * len(COVARIANCE_TYPES)} runs):")
    sweep_rows = []
    fitted_models = {}
    for cov_type in COVARIANCE_TYPES:
        for k in N_COMPONENTS_RANGE:
            params = {
                "n_components": k,
                "covariance_type": cov_type,
                "n_init": TUNING_N_INIT,
                "max_iter": TUNING_MAX_ITER,
            }
            row = dict(params)
            try:
                model, labels, fit_time, warn, reg_covar = fit_gmm_with_fallback(
                    X_prepared, params
                )
                m = score_gmm(model, X_prepared, labels, sample_idx)
            except (ValueError, np.linalg.LinAlgError) as exc:
                # A single failed configuration is logged, not fatal.
                row.update({"status": f"failed: {exc}", "converged": False})
                sweep_rows.append(row)
                print(f"  {cov_type:<9} k={k:<2}  FAILED ({exc})")
                continue

            fitted_models[(cov_type, k)] = (model, fit_time, reg_covar)
            row.update(
                {
                    "reg_covar": reg_covar,
                    "status": "ok",
                    "bic": round(m["bic"], 2),
                    "aic": round(m["aic"], 2),
                    "avg_log_likelihood": round(m["avg_log_likelihood"], 4),
                    "converged": m["converged"],
                    "n_iter": m["n_iter"],
                    "n_clusters_found": m["n_clusters_found"],
                    "silhouette_10k": round(m["silhouette_10k"], 4),
                    "davies_bouldin": round(m["davies_bouldin"], 4),
                    "calinski_harabasz": round(m["calinski_harabasz"], 2),
                    "min_cluster_size": m["min_cluster_size"],
                    "min_cluster_pct": round(m["min_cluster_pct"], 2),
                    "max_cluster_pct": round(m["max_cluster_pct"], 2),
                    "mean_max_proba": round(m["mean_max_proba"], 4),
                    "fit_time_seconds": round(fit_time, 3),
                    "warning": warn,
                }
            )
            sweep_rows.append(row)
            print(
                f"  {cov_type:<9} k={k:<2}  BIC={m['bic']:>14.0f}  "
                f"sil={m['silhouette_10k']:.4f}  DBI={m['davies_bouldin']:.4f}  "
                f"min%={m['min_cluster_pct']:5.2f}  ({fit_time:.1f}s)"
            )

    sweep_df = pd.DataFrame(sweep_rows)
    best_row, scored_sweep_df = select_best_gmm(sweep_df)
    scored_sweep_df.to_csv(METRICS_DIR / "gmm_sweep.csv", index=False)

    best_cov = str(best_row["covariance_type"])
    best_k = int(best_row["n_components"])
    tuned_model, tuned_time, tuned_reg_covar = fitted_models[(best_cov, best_k)]
    tuned_labels = tuned_model.predict(X_prepared)
    tuned_metrics = score_gmm(tuned_model, X_prepared, tuned_labels, sample_idx)
    tuned_params = {
        "n_components": best_k,
        "covariance_type": best_cov,
        "n_init": TUNING_N_INIT,
        "max_iter": TUNING_MAX_ITER,
        "reg_covar": tuned_reg_covar,
    }
    print(
        f"\nTuned GMM (n_components={best_k}, covariance_type='{best_cov}'):\n"
        f"  BIC={tuned_metrics['bic']:.0f}, "
        f"silhouette_10k={tuned_metrics['silhouette_10k']:.4f}, "
        f"davies_bouldin={tuned_metrics['davies_bouldin']:.4f}, "
        f"calinski_harabasz={tuned_metrics['calinski_harabasz']:.2f}, "
        f"min_cluster_pct={tuned_metrics['min_cluster_pct']:.2f}%"
    )

    n_failed_share = int(
        ((sweep_df["status"] == "ok")
         & (sweep_df["min_cluster_pct"] < MIN_CLUSTER_SHARE_PCT)).sum()
    )
    print(f"Runs rejected by the 3% minimum cluster share rule: {n_failed_share}")

    # 3. Shared metrics JSON (read by rebuild_model_comparison and the app)
    gmm_json = {
        "model": "GMM",
        "baseline": contract_entry(BASELINE_PARAMS, baseline_metrics, baseline_time),
        "tuned": contract_entry(tuned_params, tuned_metrics, tuned_time),
        "search_space": {
            "n_components": N_COMPONENTS_RANGE,
            "covariance_type": COVARIANCE_TYPES,
            "n_init": TUNING_N_INIT,
            "max_iter": TUNING_MAX_ITER,
            "reg_covar": f"{DEFAULT_REG_COVAR} (fallback {FALLBACK_REG_COVAR} on failure)",
        },
        "selection_criterion": SELECTION_CRITERION,
        "n_rows": int(len(X_raw)),
        "n_encoded_features": int(X_prepared.shape[1]),
    }
    (METRICS_DIR / "gmm_metrics.json").write_text(
        json.dumps(gmm_json, indent=2), encoding="utf-8"
    )
    rebuild_model_comparison(METRICS_DIR)

    # 4. Saved artifacts: the already-fitted preprocessor + GMM, as one pipeline.
    #    Not the deployed model; compare_and_profile.py decides that.
    for name, model in [("gmm_baseline", baseline_model), ("gmm_tuned", tuned_model)]:
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        joblib.dump(pipeline, ARTIFACT_DIR / f"{name}.joblib")

    # 5. Figure
    plot_bic_aic(scored_sweep_df, best_row, FIGURES_DIR / "gmm_bic_aic.png")

    print(f"\nSaved metrics to:   {METRICS_DIR}")
    print(f"Saved figure to:    {FIGURES_DIR / 'gmm_bic_aic.png'}")
    print(f"Saved artifacts to: {ARTIFACT_DIR} (git-ignored)")


if __name__ == "__main__":
    main()
