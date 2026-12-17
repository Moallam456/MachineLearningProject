"""Milestone 2 PCA dimensionality reduction & 2D cluster visualization.

Run from the repository root (after kmeans_experiment):
    python -m src.clustering.pca_analysis
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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


def _load_tuned_kmeans_params():
    """Load tuned K-Means hyperparameters from saved JSON or metadata."""
    metrics_path = METRICS_DIR / "kmeans_metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        return payload["tuned"]["params"]

    meta_path = ARTIFACT_DIR / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta["params"]

    return {"n_clusters": 4, "init": "k-means++", "n_init": 20, "max_iter": 500}


def _evaluate_space(X_rep, X_orig, labels, sample_idx):
    """Evaluate clustering both in its own representation and in original space."""
    return {
        "silhouette_10k_rep_space": round(
            float(silhouette_score(X_rep[sample_idx], labels[sample_idx])), 4
        ),
        "davies_bouldin_rep_space": round(
            float(davies_bouldin_score(X_rep, labels)), 4
        ),
        "calinski_harabasz_rep_space": round(
            float(calinski_harabasz_score(X_rep, labels)), 2
        ),
        "silhouette_10k_orig_space": round(
            float(silhouette_score(X_orig[sample_idx], labels[sample_idx])), 4
        ),
        "davies_bouldin_orig_space": round(
            float(davies_bouldin_score(X_orig, labels)), 4
        ),
    }


def plot_explained_variance(pca_df, thresholds, output_path):
    """Plot per-component and cumulative explained variance with thresholds."""
    fig, ax1 = plt.subplots(figsize=(10, 5), constrained_layout=True)
    comps = pca_df["component"]

    ax1.bar(
        comps,
        pca_df["explained_variance_ratio"] * 100.0,
        alpha=0.65,
        color="#4c78a8",
        label="Individual variance (%)",
    )
    ax1.plot(
        comps,
        pca_df["cumulative_variance_ratio"] * 100.0,
        color="#d62728",
        marker="o",
        markersize=4,
        linewidth=2,
        label="Cumulative variance (%)",
    )

    styles = [(85, "#2ca02c", "--"), (90, "#ff7f0e", "-."), (95, "#9467bd", ":")]
    for pct, color, ls in styles:
        n_comp = thresholds[pct]
        ax1.axhline(pct, color=color, linestyle=ls, linewidth=1.2)
        ax1.axvline(n_comp, color=color, linestyle=ls, linewidth=1.2)
        ax1.text(
            n_comp + 0.3,
            pct - 4.0,
            f"{pct}% -> {n_comp} PCs",
            color=color,
            fontsize=8.5,
            fontweight="bold",
        )

    ax1.set_title("PCA Explained Variance on Standardized Clustering Matrix")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance (%)")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(comps[::2] if len(comps) > 15 else comps)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="center right")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pca_2d_clusters(
    Z_2d,
    labels,
    sample_idx,
    centroids_2d,
    segment_names,
    pc1_pct,
    pc2_pct,
    output_path,
):
    """Plot 2D PCA projection on the 10k deterministic sample with centroids."""
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    Z_sample = Z_2d[sample_idx]
    labels_sample = labels[sample_idx]

    unique_ids = sorted(np.unique(labels))
    palette = plt.cm.tab10(np.linspace(0, 0.85, max(len(unique_ids), 2)))

    for idx, cid in enumerate(unique_ids):
        mask = labels_sample == cid
        seg_label = segment_names.get(str(cid), f"Cluster {cid}")
        ax.scatter(
            Z_sample[mask, 0],
            Z_sample[mask, 1],
            s=14,
            alpha=0.45,
            color=palette[idx],
            label=f"C{cid}: {seg_label}",
            edgecolors="none",
        )

    # Overlay projected centroids
    for idx, cid in enumerate(unique_ids):
        cx, cy = centroids_2d[cid]
        ax.scatter(
            [cx],
            [cy],
            s=180,
            color=palette[idx],
            edgecolors="black",
            linewidths=1.8,
            marker="X",
            zorder=10,
        )
        ax.annotate(
            f"C{cid}",
            (cx, cy),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
        )

    ax.set_title(
        f"2D PCA Projection of Tuned K-Means Clusters (10k Sample, "
        f"Total Variance: {pc1_pct + pc2_pct:.1f}%)"
    )
    ax.set_xlabel(f"PC1 ({pc1_pct:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pc2_pct:.1f}% variance)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5, markerscale=1.6)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_loadings_heatmap(pca_full, feature_names, output_path, top_n=14, n_pcs=4):
    """Plot loadings heatmap for top contributing features across PC1..PC4."""
    n_pcs = min(n_pcs, pca_full.components_.shape[0])
    loadings = pd.DataFrame(
        pca_full.components_[:n_pcs].T,
        index=[
            name.replace("skewed_num__", "")
            .replace("reg_num__", "")
            .replace("sparse_num__", "")
            .replace("season__", "")
            .replace("cat__", "")
            for name in feature_names
        ],
        columns=[f"PC{i+1}" for i in range(n_pcs)],
    )
    importance = loadings.abs().max(axis=1).sort_values(ascending=False)
    top_features = importance.head(top_n).index
    sub = loadings.loc[top_features]

    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    im = ax.imshow(sub.to_numpy(), cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")

    ax.set_xticks(np.arange(n_pcs))
    ax.set_xticklabels(sub.columns)
    ax.set_yticks(np.arange(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=8.5)

    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            val = sub.iloc[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if abs(val) > 0.35 else "black",
            )

    fig.colorbar(im, ax=ax, label="Component loading")
    ax.set_title("Top Feature Loadings Across PC1 - PC4")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, _ = load_clustering_data()

    # Load existing fitted preprocessor/model if present so labels stay consistent.
    preprocessor_path = ARTIFACT_DIR / "clustering_preprocessor.joblib"
    if preprocessor_path.exists():
        preprocessor = joblib.load(preprocessor_path)
        X_prepared = preprocessor.transform(X_raw)
    else:
        preprocessor = build_clustering_preprocessor()
        X_prepared = preprocessor.fit_transform(X_raw)

    feature_names = preprocessor.named_steps["columns"].get_feature_names_out()
    sample_idx = get_silhouette_sample_indices(len(X_prepared), random_state=RANDOM_STATE)

    # 1. Full PCA spectrum
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_prepared)

    ratios = pca_full.explained_variance_ratio_
    cum_ratios = np.cumsum(ratios)
    pca_df = pd.DataFrame(
        {
            "component": np.arange(1, len(ratios) + 1),
            "explained_variance": pca_full.explained_variance_,
            "explained_variance_ratio": ratios,
            "cumulative_variance_ratio": cum_ratios,
        }
    )
    pca_df.to_csv(METRICS_DIR / "pca_explained_variance.csv", index=False)

    thresholds = {}
    for pct in (80, 85, 90, 95):
        n_comp = int(np.searchsorted(cum_ratios, pct / 100.0) + 1)
        thresholds[pct] = min(n_comp, len(ratios))

    print("PCA cumulative variance thresholds:")
    for pct, n_comp in thresholds.items():
        print(f"  {pct}% variance -> {n_comp} / {len(ratios)} components")

    # 2. Compare Original vs PCA-reduced spaces with tuned K-Means config
    tuned_params = _load_tuned_kmeans_params()
    tuned_k = int(tuned_params.get("n_clusters", 4))
    tuned_init = str(tuned_params.get("init", "k-means++"))
    tuned_n_init = int(tuned_params.get("n_init", 20))
    tuned_max_iter = int(tuned_params.get("max_iter", 500))

    comparison_rows = []
    configs = [
        ("Original (Full feature space)", None),
        (f"PCA (85% variance, {thresholds[85]} PCs)", thresholds[85]),
        (f"PCA (90% variance, {thresholds[90]} PCs)", thresholds[90]),
        (f"PCA (95% variance, {thresholds[95]} PCs)", thresholds[95]),
        ("PCA (2 components - visualization)", 2),
    ]

    for label_name, n_comp in configs:
        t0 = time.perf_counter()
        if n_comp is None:
            X_rep = X_prepared
        else:
            pca_step = PCA(n_components=n_comp, random_state=RANDOM_STATE)
            X_rep = pca_step.fit_transform(X_prepared)

        km = KMeans(
            n_clusters=tuned_k,
            init=tuned_init,
            n_init=tuned_n_init,
            max_iter=tuned_max_iter,
            random_state=RANDOM_STATE,
        )
        labels = km.fit_predict(X_rep)
        elapsed = time.perf_counter() - t0
        metrics = _evaluate_space(X_rep, X_prepared, labels, sample_idx)
        comparison_rows.append(
            {
                "representation": label_name,
                "n_dimensions": int(X_rep.shape[1]),
                "n_clusters": tuned_k,
                "fit_time_seconds": round(elapsed, 3),
                **metrics,
            }
        )

    # Also include Baseline k=3 on Original space for direct reference
    km_base = KMeans(
        n_clusters=3,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    base_labels = km_base.fit_predict(X_prepared)
    base_elapsed = time.perf_counter() - t0
    comparison_rows.append(
        {
            "representation": "Original (Baseline k=3 reference)",
            "n_dimensions": int(X_prepared.shape[1]),
            "n_clusters": 3,
            "fit_time_seconds": round(base_elapsed, 3),
            **_evaluate_space(X_prepared, X_prepared, base_labels, sample_idx),
        }
    )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(METRICS_DIR / "pca_clustering_comparison.csv", index=False)
    print("\nPCA vs Original clustering comparison:")
    print(comp_df.to_string(index=False))

    # 3. Fit and save 2D PCA pipeline for live app projection
    pca_2d_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
        ]
    )
    # Reuse already-fitted preprocessor so transform matches clustering_model.joblib
    pca_2d_only = PCA(n_components=2, random_state=RANDOM_STATE)
    Z_2d = pca_2d_only.fit_transform(X_prepared)
    pca_2d_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("pca", pca_2d_only),
        ]
    )
    joblib.dump(pca_2d_pipeline, ARTIFACT_DIR / "pca_2d.joblib")

    # Get tuned cluster labels & centroids from saved tuned model if available
    tuned_model_path = ARTIFACT_DIR / "clustering_model.joblib"
    if tuned_model_path.exists():
        tuned_pipeline = joblib.load(tuned_model_path)
        tuned_labels = tuned_pipeline.predict(X_raw)
        centroids_orig = tuned_pipeline.named_steps["model"].cluster_centers_
        centroids_2d = pca_2d_only.transform(centroids_orig)
    else:
        km_tmp = KMeans(
            n_clusters=tuned_k,
            init=tuned_init,
            n_init=tuned_n_init,
            max_iter=tuned_max_iter,
            random_state=RANDOM_STATE,
        )
        tuned_labels = km_tmp.fit_predict(X_prepared)
        centroids_2d = pca_2d_only.transform(km_tmp.cluster_centers_)

    meta_path = ARTIFACT_DIR / "metadata.json"
    segment_names = {}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        for cid_str, info in metadata.get("cluster_profiles", {}).items():
            segment_names[cid_str] = info["segment_name"]
    else:
        metadata = {}

    pc1_pct = float(pca_2d_only.explained_variance_ratio_[0] * 100.0)
    pc2_pct = float(pca_2d_only.explained_variance_ratio_[1] * 100.0)

    metadata["pca"] = {
        "n_original_features": int(X_prepared.shape[1]),
        "pc1_var_pct": round(pc1_pct, 2),
        "pc2_var_pct": round(pc2_pct, 2),
        "var_2d_pct": round(pc1_pct + pc2_pct, 2),
        "n_components_80": thresholds[80],
        "n_components_85": thresholds[85],
        "n_components_90": thresholds[90],
        "n_components_95": thresholds[95],
        "projected_centroids": {
            str(cid): [round(float(centroids_2d[cid, 0]), 4), round(float(centroids_2d[cid, 1]), 4)]
            for cid in range(len(centroids_2d))
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 4. Generate figures
    plot_explained_variance(
        pca_df,
        thresholds=thresholds,
        output_path=FIGURES_DIR / "pca_explained_variance.png",
    )
    plot_pca_2d_clusters(
        Z_2d=Z_2d,
        labels=tuned_labels,
        sample_idx=sample_idx,
        centroids_2d=centroids_2d,
        segment_names=segment_names,
        pc1_pct=pc1_pct,
        pc2_pct=pc2_pct,
        output_path=FIGURES_DIR / "pca_2d_clusters.png",
    )
    plot_loadings_heatmap(
        pca_full=pca_full,
        feature_names=feature_names,
        output_path=FIGURES_DIR / "pca_loadings_heatmap.png",
    )
    print(f"\nSaved pca_2d.joblib and updated metadata.json in {ARTIFACT_DIR}")
    print(f"Saved PCA figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
