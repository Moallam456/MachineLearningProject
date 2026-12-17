"""Milestone 2 clustering comparison: K-Means vs GMM vs Agglomerative.

Track B step C. Run after the three experiment scripts:
    python -m src.clustering.kmeans_experiment        (Track A)
    python -m src.clustering.gmm_experiment           (Track B)
    python -m src.clustering.hierarchical_experiment  (Track B)
    python -m src.clustering.compare_and_profile

What it does:
1. Rebuilds model_comparison.csv from the three *_metrics.json files.
2. Writes the GMM and Agglomerative search spaces into search_spaces.csv
   next to the K-Means rows.
3. Refits all six models (baseline + tuned per algorithm) from the parameters
   saved in their JSON files, checks that the scores reproduce, and scores all
   of them on the SAME fixed 10,000-row sample. Agglomerative clustering can
   only run on that sample (O(N^2) memory), so this is the only like-for-like
   comparison: Calinski-Harabasz in particular grows with the number of rows.
4. Measures how much the tuned partitions agree (Adjusted Rand Index).
5. Decides the deployed model. GMM replaces K-Means only if the tuned GMM beats
   the tuned K-Means on BOTH Silhouette (higher) and Davies-Bouldin (lower)
   with every cluster >= 3% of bookings. Agglomerative is never deployed
   because it cannot assign new bookings (no predict method).

Outputs:
    outputs/metrics/clustering/model_comparison.csv       (rebuilt)
    outputs/metrics/clustering/search_spaces.csv          (K-Means + GMM + Agglomerative)
    outputs/metrics/clustering/fair_comparison_10k.csv    all six models on the same sample
    outputs/metrics/clustering/partition_agreement_10k.csv  ARI between tuned models
    outputs/metrics/clustering/clustering_selection.json  deployment decision and reasons
    outputs/figures/clustering/clustering_comparison_10k.png
Only if GMM wins (it does not with the current results):
    artifacts/clustering/clustering_model.joblib, artifacts/clustering/metadata.json,
    outputs/metrics/clustering/gmm_cluster_profiles.csv
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.clustering.kmeans_experiment import (  # noqa: E402
    build_cluster_profiles,
    evaluate_clustering,
    rebuild_model_comparison,
)
from src.preprocessing.clustering import (  # noqa: E402
    CLUSTERING_FEATURES,
    RANDOM_STATE,
    build_clustering_preprocessor,
    get_silhouette_sample_indices,
    load_clustering_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "clustering"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "clustering"

METRIC_FILES = {
    "KMeans": "kmeans_metrics.json",
    "GMM": "gmm_metrics.json",
    "Agglomerative": "hierarchical_metrics.json",
}
MIN_CLUSTER_SHARE_PCT = 3.0
# Allowed difference when checking that a refit reproduces the saved scores
# (the JSON files store silhouette and Davies-Bouldin rounded to 4 decimals).
REPRODUCE_TOLERANCE = 1e-3

DEPLOYMENT_RULE = (
    "GMM replaces K-Means as the deployed model only if the tuned GMM has every "
    "cluster >= 3% of bookings AND beats the tuned K-Means on both Silhouette "
    "(higher) and Davies-Bouldin (lower), using the full-data metrics. "
    "Agglomerative clustering is not deployable: it has no predict method for "
    "new bookings."
)


def load_metrics_jsons():
    payloads = {}
    for algo, name in METRIC_FILES.items():
        path = METRICS_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run the {algo} experiment script first."
            )
        payloads[algo] = json.loads(path.read_text(encoding="utf-8"))
    return payloads


def build_estimator(algo, params):
    """Recreate an unfitted estimator from the parameters stored in its JSON."""
    if algo == "KMeans":
        return KMeans(random_state=RANDOM_STATE, **params)
    if algo == "GMM":
        return GaussianMixture(random_state=RANDOM_STATE, **params)
    if algo == "Agglomerative":
        return AgglomerativeClustering(**params)
    raise ValueError(f"Unknown algorithm: {algo}")


def refit_all(payloads, X_prepared, X_sub):
    """Refit baseline and tuned models; return labels and fitted estimators.

    K-Means and GMM are fitted on all rows (as in their experiments);
    Agglomerative on the 10,000-row sample.
    """
    results = {}
    for algo, payload in payloads.items():
        X_fit = X_sub if algo == "Agglomerative" else X_prepared
        for version in ("baseline", "tuned"):
            params = payload[version]["params"]
            estimator = build_estimator(algo, params)
            t0 = time.perf_counter()
            labels = estimator.fit_predict(X_fit)
            fit_time = time.perf_counter() - t0
            results[(algo, version)] = {
                "estimator": estimator,
                "labels": labels,
                "params": params,
                "fit_rows": len(X_fit),
                "fit_time_seconds": fit_time,
            }
            print(f"  refit {algo:<13} {version:<8} on {len(X_fit):>6} rows ({fit_time:.1f}s)")
    return results


def check_reproduction(payloads, results, X_prepared, X_sub, sample_idx):
    """Confirm each refit gives the same scores as its experiment script."""
    rows = []
    for (algo, version), res in results.items():
        if algo == "Agglomerative":
            m = evaluate_clustering(X_sub, res["labels"], np.arange(len(X_sub)))
        else:
            m = evaluate_clustering(X_prepared, res["labels"], sample_idx)
        saved = payloads[algo][version]
        diff_sil = abs(m["silhouette_10k"] - saved["silhouette_10k"])
        diff_dbi = abs(m["davies_bouldin"] - saved["davies_bouldin"])
        ok = diff_sil <= REPRODUCE_TOLERANCE and diff_dbi <= REPRODUCE_TOLERANCE
        rows.append(
            {"algorithm": algo, "version": version, "reproduced": ok,
             "silhouette_diff": round(diff_sil, 5), "davies_bouldin_diff": round(diff_dbi, 5)}
        )
    check_df = pd.DataFrame(rows)
    if not check_df["reproduced"].all():
        print("\nWARNING: some refits do not match their saved metrics. Re-run the")
        print("experiment scripts so the JSON files match the current code:")
        print(check_df[~check_df["reproduced"]].to_string(index=False))
    else:
        print("  all six refits reproduce their saved Silhouette and Davies-Bouldin")
    return check_df


def fair_comparison(results, sample_idx, X_sub):
    """Score all six models on the same 10,000 rows."""
    rows = []
    for (algo, version), res in results.items():
        labels = res["labels"]
        labels_sub = labels if algo == "Agglomerative" else labels[sample_idx]
        m = evaluate_clustering(X_sub, labels_sub, np.arange(len(X_sub)))
        rows.append(
            {
                "algorithm": algo,
                "version": version,
                "params": json.dumps(res["params"]),
                "fitted_on_rows": res["fit_rows"],
                "evaluated_on_rows": len(X_sub),
                "n_clusters": m["n_clusters_found"],
                "silhouette": round(m["silhouette_10k"], 4),
                "davies_bouldin": round(m["davies_bouldin"], 4),
                "calinski_harabasz": round(m["calinski_harabasz"], 2),
                "min_cluster_pct_in_sample": round(m["min_cluster_pct"], 2),
            }
        )
    return pd.DataFrame(rows)


def partition_agreement(results, sample_idx):
    """Adjusted Rand Index between the tuned partitions on the 10k sample.

    1 = identical groupings, about 0 = no more agreement than chance.
    """
    tuned = {}
    for algo in METRIC_FILES:
        labels = results[(algo, "tuned")]["labels"]
        tuned[algo] = labels if algo == "Agglomerative" else labels[sample_idx]
    names = list(tuned)
    matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            matrix.loc[a, b] = round(adjusted_rand_score(tuned[a], tuned[b]), 4)
    return matrix


def write_search_spaces(payloads):
    """Keep the K-Means rows written by kmeans_experiment; (re)write GMM + Agglomerative."""
    path = METRICS_DIR / "search_spaces.csv"
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["algorithm", "hyperparameter", "search_space", "best_value"]
    )
    kept = existing[~existing["algorithm"].isin(["GMM", "Agglomerative"])]

    new_rows = []
    for algo in ("GMM", "Agglomerative"):
        space = payloads[algo]["search_space"]
        best = payloads[algo]["tuned"]["params"]
        for hyperparameter, values in space.items():
            if isinstance(values, list):
                search = ", ".join(str(v) for v in values)
            else:
                search = f"fixed {values}"
            new_rows.append(
                {
                    "algorithm": algo,
                    "hyperparameter": hyperparameter,
                    "search_space": search,
                    "best_value": str(best.get(hyperparameter, values)),
                }
            )
    combined = pd.concat([kept, pd.DataFrame(new_rows)], ignore_index=True)
    combined.to_csv(path, index=False)
    return combined


def decide_deployment(payloads):
    """Apply DEPLOYMENT_RULE to the full-data tuned metrics."""
    km = payloads["KMeans"]["tuned"]
    gmm = payloads["GMM"]["tuned"]
    checks = {
        "gmm_min_cluster_pct_ok": gmm["min_cluster_pct"] >= MIN_CLUSTER_SHARE_PCT,
        "gmm_higher_silhouette": gmm["silhouette_10k"] > km["silhouette_10k"],
        "gmm_lower_davies_bouldin": gmm["davies_bouldin"] < km["davies_bouldin"],
    }
    deploy_gmm = all(checks.values())
    return ("GMM" if deploy_gmm else "KMeans"), checks


def deploy_gmm(results, df_clean, X_raw, preprocessor):
    """Save the tuned GMM as the deployed model with unscaled cluster profiles.

    Only called when GMM wins under DEPLOYMENT_RULE.
    """
    res = results[("GMM", "tuned")]
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", res["estimator"])])
    labels = pipeline.predict(X_raw)

    profiles_df = build_cluster_profiles(df_clean, labels)
    profiles_df.to_csv(METRICS_DIR / "gmm_cluster_profiles.csv", index=False)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_DIR / "clustering_model.joblib")

    gmm_json = json.loads((METRICS_DIR / "gmm_metrics.json").read_text(encoding="utf-8"))
    metadata_path = ARTIFACT_DIR / "metadata.json"
    existing = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    profile_keys = [
        "segment_name", "description", "bookings", "share_pct", "mean_adr",
        "mean_lead_time", "mean_total_nights", "repeated_guest_pct",
        "top_market_segment", "top_deposit_type", "top_customer_type",
    ]
    cluster_profiles = {}
    for _, row in profiles_df.iterrows():
        entry = {}
        for key in profile_keys:
            value = row[key]
            entry[key] = value.item() if hasattr(value, "item") else value
        cluster_profiles[str(int(row["cluster_id"]))] = entry

    metadata = {
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "selected_model": "gmm_tuned",
        "algorithm": "GMM",
        "n_clusters": int(res["params"]["n_components"]),
        "params": res["params"],
        "metrics": gmm_json["tuned"],
        "baseline_metrics": gmm_json["baseline"],
        "selection_criterion": DEPLOYMENT_RULE,
        "features": CLUSTERING_FEATURES,
        "n_rows": int(len(X_raw)),
        "n_encoded_features": int(gmm_json["n_encoded_features"]),
        "cluster_profiles": cluster_profiles,
        "sklearn_version": sklearn.__version__,
    }
    if "pca" in existing:
        # PCA variance figures still apply; the projected centroids were K-Means
        # centroids, so they are dropped rather than shown for the wrong model.
        pca_info = dict(existing["pca"])
        pca_info.pop("projected_centroids", None)
        metadata["pca"] = pca_info
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return profiles_df


def plot_fair_comparison(fair_df, output_path):
    """Bar chart of the three shared metrics for all six models on the 10k sample."""
    algos = list(METRIC_FILES)
    x = np.arange(len(algos))
    width = 0.38
    panels = [
        ("silhouette", "Silhouette (higher is better)"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, (metric, title) in zip(axes, panels):
        for offset, version, color in [
            (-width / 2, "baseline", "#9db4d3"),
            (width / 2, "tuned", "#2f5f98"),
        ]:
            values = [
                fair_df[(fair_df["algorithm"] == a) & (fair_df["version"] == version)][metric].iloc[0]
                for a in algos
            ]
            bars = ax.bar(x + offset, values, width, label=version, color=color)
            fmt = "{:.0f}" if metric == "calinski_harabasz" else "{:.3f}"
            ax.bar_label(bars, labels=[fmt.format(v) for v in values], fontsize=8, padding=2)
        ax.set_xticks(x, algos)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.margins(y=0.15)
    axes[0].legend()
    fig.suptitle("All clustering models scored on the same fixed 10,000-row sample")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    payloads = load_metrics_jsons()
    df_clean, X_raw, _ = load_clustering_data()
    preprocessor = build_clustering_preprocessor()
    X_prepared = preprocessor.fit_transform(X_raw)
    sample_idx = get_silhouette_sample_indices(len(X_prepared), random_state=RANDOM_STATE)
    X_sub = X_prepared[sample_idx]

    # 1-2. Full-data comparison table and search spaces
    comparison_df = rebuild_model_comparison(METRICS_DIR)
    spaces_df = write_search_spaces(payloads)
    print("Model comparison (as reported by each experiment):")
    print(comparison_df.drop(columns=["params"]).to_string(index=False))

    # 3. Refit, verify, and score everything on the same 10k sample
    print("\nRefitting baseline and tuned models from their saved parameters:")
    results = refit_all(payloads, X_prepared, X_sub)
    check_df = check_reproduction(payloads, results, X_prepared, X_sub, sample_idx)

    fair_df = fair_comparison(results, sample_idx, X_sub)
    fair_df.to_csv(METRICS_DIR / "fair_comparison_10k.csv", index=False)
    print("\nLike-for-like comparison on the same 10,000 rows:")
    print(fair_df.drop(columns=["params"]).to_string(index=False))

    # 4. Agreement between the tuned partitions
    agreement = partition_agreement(results, sample_idx)
    agreement.to_csv(METRICS_DIR / "partition_agreement_10k.csv")
    print("\nAdjusted Rand Index between tuned models (1 = identical groupings):")
    print(agreement.to_string())

    # 5. Deployment decision
    deployed, checks = decide_deployment(payloads)
    print(f"\nDeployment rule checks: {checks}")
    if deployed == "GMM":
        profiles_df = deploy_gmm(results, df_clean, X_raw, preprocessor)
        print("GMM wins: saved clustering_model.joblib, metadata.json and gmm_cluster_profiles.csv")
        print(profiles_df[["cluster_id", "segment_name", "bookings", "share_pct"]].to_string(index=False))
    else:
        print("K-Means stays the deployed model; artifacts/clustering is unchanged.")

    selection = {
        "deployed_algorithm": deployed,
        "deployment_rule": DEPLOYMENT_RULE,
        "checks": checks,
        "tuned_full_data_metrics": {algo: payloads[algo]["tuned"] for algo in payloads},
        "refits_reproduced": bool(check_df["reproduced"].all()),
        "note": (
            "Agglomerative metrics in model_comparison.csv are computed on the "
            "10,000-row sample, K-Means and GMM on all 53,042 rows; see "
            "fair_comparison_10k.csv for all six models on the same sample."
        ),
    }
    (METRICS_DIR / "clustering_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    plot_fair_comparison(fair_df, FIGURES_DIR / "clustering_comparison_10k.png")

    print(f"\nSearch spaces: {len(spaces_df)} rows in search_spaces.csv")
    print(f"Saved metrics to: {METRICS_DIR}")
    print(f"Saved figure to:  {FIGURES_DIR / 'clustering_comparison_10k.png'}")


if __name__ == "__main__":
    main()
