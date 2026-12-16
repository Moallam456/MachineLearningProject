"""Milestone 2 Agglomerative Hierarchical Clustering baseline and tuning.

Track B of the clustering task. Uses the same leakage-safe rows and 43-feature
preprocessing as K-Means and GMM.

Sampling (documented constraint): agglomerative clustering stores pairwise
distances between all points, so memory grows with O(N^2). For all 53,042
rows that is about 1.4 billion pairs (over 11 GB as float64), which is not
practical on a laptop. The algorithm is therefore fitted and evaluated on the
fixed, reproducible 10,000-row sample from get_silhouette_sample_indices()
(seed 42), the same rows used for every Silhouette score in this project. The
project specification explicitly allows a documented sample for this step.

Run from the repository root:
    python -m src.clustering.hierarchical_experiment

Outputs:
    outputs/metrics/clustering/hierarchical_sweep.csv          all 21 tuning runs
    outputs/metrics/clustering/hierarchical_metrics.json       baseline vs tuned (shared contract)
    outputs/metrics/clustering/model_comparison.csv            rebuilt to include Agglomerative
    outputs/figures/clustering/hierarchical_dendrogram.png     truncated Ward dendrogram

No .joblib artifact is saved: AgglomerativeClustering cannot assign new
bookings (it has no predict method), so it is analysed here but never deployed.
"""

import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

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
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "clustering"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "clustering"

# Baseline: the untuned configuration from the Track B handover.
BASELINE_PARAMS = {"n_clusters": 3, "linkage": "ward"}

# Search space: 7 cluster counts x 3 linkage rules = 21 runs.
N_CLUSTERS_RANGE = list(range(2, 9))
LINKAGES = ["ward", "complete", "average"]

# Same selection rule as K-Means, so the tuned models are chosen the same way.
MIN_CLUSTER_SHARE_PCT = 3.0
MIN_N_CLUSTERS_FOR_SELECTION = 3

# Truncated dendrogram: show only the last 20 merges.
DENDROGRAM_LAST_P = 20

SELECTION_CRITERION = (
    "Same rule as K-Means: among n_clusters in [3..8] with min_cluster_pct >= "
    "3.0%, maximize the equal-weight composite score 0.5 * norm(silhouette) + "
    "0.5 * norm(-davies_bouldin). All metrics are computed on the fixed "
    "10,000-row sample. No supervised labels are used."
)


def fit_agglomerative(X_sub, params):
    """Fit one AgglomerativeClustering model and return (labels, fit_time)."""
    model = AgglomerativeClustering(**params)
    t0 = time.perf_counter()
    labels = model.fit_predict(X_sub)
    return labels, time.perf_counter() - t0


def select_best_hierarchical(sweep_df):
    """Apply the K-Means selection rule to the hierarchical sweep.

    1. Exclude solutions where any cluster holds < 3% of the sample (typical
       for complete/average linkage, which split off a few outlier bookings).
    2. Require n_clusters >= 3 (n_clusters = 2 stays in the sweep for reference).
    3. Rank by 0.5 * norm(silhouette) + 0.5 * norm(-davies_bouldin).
    """
    eligible = sweep_df[
        (sweep_df["min_cluster_pct"] >= MIN_CLUSTER_SHARE_PCT)
        & (sweep_df["n_clusters"] >= MIN_N_CLUSTERS_FOR_SELECTION)
    ].copy()
    if eligible.empty:
        raise RuntimeError(
            "No hierarchical configuration has n_clusters >= 3 and every "
            f"cluster >= {MIN_CLUSTER_SHARE_PCT}% of the sample."
        )

    def normalize(values, higher_is_better):
        span = values.max() - values.min()
        if span <= 1e-12:
            return pd.Series(1.0, index=values.index)
        scaled = (values - values.min()) / span
        return scaled if higher_is_better else 1.0 - scaled

    eligible["composite_score"] = 0.5 * normalize(
        eligible["silhouette_10k"], higher_is_better=True
    ) + 0.5 * normalize(eligible["davies_bouldin"], higher_is_better=False)

    best_row = eligible.sort_values(
        by=["composite_score", "silhouette_10k", "calinski_harabasz"],
        ascending=False,
    ).iloc[0]

    scored = sweep_df.copy()
    scored["composite_score"] = eligible["composite_score"]
    scored["eligible"] = scored.index.isin(eligible.index)
    scored["selected"] = scored.index == best_row.name
    return best_row, scored


def plot_dendrogram(X_sub, selected_ward_k, output_path):
    """Save a truncated Ward dendrogram of the 10,000-row sample.

    If the tuned model uses Ward linkage, a dashed line marks where the tree is
    cut to give the selected number of clusters.
    """
    Z = linkage(X_sub, method="ward")

    cut_height = None
    if selected_ward_k is not None:
        # Merge heights are sorted; cutting between the k-th and (k-1)-th last
        # merges leaves exactly k clusters.
        cut_height = 0.5 * (Z[-selected_ward_k, 2] + Z[-(selected_ward_k - 1), 2])

    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=DENDROGRAM_LAST_P,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=9,
        color_threshold=cut_height if cut_height is not None else 0.7 * Z[-1, 2],
        above_threshold_color="grey",
        ax=ax,
    )
    if cut_height is not None:
        ax.axhline(
            cut_height,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"cut for selected n_clusters = {selected_ward_k}",
        )
        ax.legend(loc="upper right")
    ax.set_title(
        "Agglomerative clustering, Ward linkage "
        f"(10,000-row sample, last {DENDROGRAM_LAST_P} merges shown)"
    )
    ax.set_xlabel("Cluster size (number of bookings in each truncated branch)")
    ax.set_ylabel("Ward merge distance")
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
        "n_clusters_found": metrics["n_clusters_found"],
    }


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, _ = load_clustering_data()
    preprocessor = build_clustering_preprocessor()
    X_prepared = preprocessor.fit_transform(X_raw)
    sample_idx = get_silhouette_sample_indices(len(X_prepared), random_state=RANDOM_STATE)
    X_sub = X_prepared[sample_idx]
    # Every metric below uses all 10,000 sampled rows.
    all_sub_rows = np.arange(len(X_sub))
    print(
        f"Prepared matrix: {X_prepared.shape}; hierarchical sample: {X_sub.shape} "
        f"(seed {RANDOM_STATE})"
    )

    # 1. Baseline
    baseline_labels, baseline_time = fit_agglomerative(X_sub, BASELINE_PARAMS)
    baseline_metrics = evaluate_clustering(X_sub, baseline_labels, all_sub_rows)
    print(
        "\nBaseline Agglomerative (n_clusters=3, linkage='ward'):\n"
        f"  silhouette_10k={baseline_metrics['silhouette_10k']:.4f}, "
        f"davies_bouldin={baseline_metrics['davies_bouldin']:.4f}, "
        f"calinski_harabasz={baseline_metrics['calinski_harabasz']:.2f}, "
        f"min_cluster_pct={baseline_metrics['min_cluster_pct']:.2f}%"
    )

    # 2. Tuning sweep: n_clusters 2..8 x linkage (21 runs)
    print(f"\nTuning sweep ({len(N_CLUSTERS_RANGE) * len(LINKAGES)} runs):")
    sweep_rows = []
    for link in LINKAGES:
        for k in N_CLUSTERS_RANGE:
            labels, fit_time = fit_agglomerative(X_sub, {"n_clusters": k, "linkage": link})
            m = evaluate_clustering(X_sub, labels, all_sub_rows)
            sweep_rows.append(
                {
                    "n_clusters": k,
                    "linkage": link,
                    "silhouette_10k": round(m["silhouette_10k"], 4),
                    "davies_bouldin": round(m["davies_bouldin"], 4),
                    "calinski_harabasz": round(m["calinski_harabasz"], 2),
                    "min_cluster_size": m["min_cluster_size"],
                    "min_cluster_pct": round(m["min_cluster_pct"], 2),
                    "max_cluster_pct": round(m["max_cluster_pct"], 2),
                    "fit_time_seconds": round(fit_time, 3),
                }
            )
            print(
                f"  {link:<8} k={k}  sil={m['silhouette_10k']:.4f}  "
                f"DBI={m['davies_bouldin']:.4f}  CHI={m['calinski_harabasz']:8.1f}  "
                f"min%={m['min_cluster_pct']:5.2f}  ({fit_time:.1f}s)"
            )

    sweep_df = pd.DataFrame(sweep_rows)
    best_row, scored_sweep_df = select_best_hierarchical(sweep_df)
    scored_sweep_df.to_csv(METRICS_DIR / "hierarchical_sweep.csv", index=False)

    best_k = int(best_row["n_clusters"])
    best_link = str(best_row["linkage"])
    tuned_params = {"n_clusters": best_k, "linkage": best_link}
    tuned_labels, tuned_time = fit_agglomerative(X_sub, tuned_params)
    tuned_metrics = evaluate_clustering(X_sub, tuned_labels, all_sub_rows)
    print(
        f"\nTuned Agglomerative (n_clusters={best_k}, linkage='{best_link}'):\n"
        f"  silhouette_10k={tuned_metrics['silhouette_10k']:.4f}, "
        f"davies_bouldin={tuned_metrics['davies_bouldin']:.4f}, "
        f"calinski_harabasz={tuned_metrics['calinski_harabasz']:.2f}, "
        f"min_cluster_pct={tuned_metrics['min_cluster_pct']:.2f}%"
    )
    n_rejected = int((sweep_df["min_cluster_pct"] < MIN_CLUSTER_SHARE_PCT).sum())
    print(f"Runs rejected by the 3% minimum cluster share rule: {n_rejected}")

    # 3. Shared metrics JSON (read by rebuild_model_comparison and the app)
    hierarchical_json = {
        "model": "Agglomerative",
        "baseline": contract_entry(BASELINE_PARAMS, baseline_metrics, baseline_time),
        "tuned": contract_entry(tuned_params, tuned_metrics, tuned_time),
        "search_space": {"n_clusters": N_CLUSTERS_RANGE, "linkage": LINKAGES},
        "selection_criterion": SELECTION_CRITERION,
        "evaluation_data": (
            "Fixed 10,000-row sample (get_silhouette_sample_indices, seed 42); "
            "Silhouette, Davies-Bouldin, Calinski-Harabasz and cluster shares "
            "are all computed on this sample because of the O(N^2) memory cost."
        ),
        "n_rows": int(len(X_sub)),
        "n_rows_full_dataset": int(len(X_prepared)),
        "n_encoded_features": int(X_sub.shape[1]),
    }
    (METRICS_DIR / "hierarchical_metrics.json").write_text(
        json.dumps(hierarchical_json, indent=2), encoding="utf-8"
    )
    rebuild_model_comparison(METRICS_DIR)

    # 4. Dendrogram (always Ward, as specified in the handover)
    plot_dendrogram(
        X_sub,
        selected_ward_k=best_k if best_link == "ward" else None,
        output_path=FIGURES_DIR / "hierarchical_dendrogram.png",
    )

    print(f"\nSaved metrics to: {METRICS_DIR}")
    print(f"Saved figure to:  {FIGURES_DIR / 'hierarchical_dendrogram.png'}")


if __name__ == "__main__":
    main()
