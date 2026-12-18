"""Milestone 2 K-Means baseline, hyperparameter tuning, and unscaled profiling.

Run from the repository root:
    python -m src.clustering.kmeans_experiment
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
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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

K_RANGE = list(range(2, 11))
INIT_OPTIONS = ["k-means++", "random"]
TUNING_N_INIT = 20
TUNING_MAX_ITER = 500
MIN_CLUSTER_SHARE_PCT = 3.0


def evaluate_clustering(X_prepared, labels, sample_idx):
    """Compute unsupervised clustering metrics on prepared features."""
    labels = np.asarray(labels)
    unique_labels, counts = np.unique(labels, return_counts=True)
    n_rows = len(labels)

    if len(unique_labels) < 2:
        raise ValueError("Clustering produced fewer than 2 clusters.")

    sil_10k = float(silhouette_score(X_prepared[sample_idx], labels[sample_idx]))
    dbi = float(davies_bouldin_score(X_prepared, labels))
    chi = float(calinski_harabasz_score(X_prepared, labels))

    min_size = int(counts.min())
    max_size = int(counts.max())
    return {
        "n_clusters_found": int(len(unique_labels)),
        "silhouette_10k": sil_10k,
        "davies_bouldin": dbi,
        "calinski_harabasz": chi,
        "min_cluster_size": min_size,
        "min_cluster_pct": float(100.0 * min_size / n_rows),
        "max_cluster_pct": float(100.0 * max_size / n_rows),
    }


def _top_category(series):
    """Return (top_value, share_pct) for a categorical Series."""
    counts = series.astype(str).str.strip().value_counts(dropna=False)
    if counts.empty:
        return "Unknown", 0.0
    top_val = str(counts.index[0])
    top_pct = 100.0 * float(counts.iloc[0]) / float(len(series))
    return top_val, top_pct


def _assign_segment_names(profiles_df):
    """Generate unique, data-accurate segment names and descriptions from unscaled stats."""
    overall_adr = float(
        np.average(profiles_df["mean_adr"], weights=profiles_df["bookings"])
    )
    overall_lead = float(
        np.average(profiles_df["mean_lead_time"], weights=profiles_df["bookings"])
    )
    overall_nights = float(
        np.average(profiles_df["mean_total_nights"], weights=profiles_df["bookings"])
    )

    used_names = set()
    names = []
    descriptions = []

    for _, row in profiles_df.iterrows():
        adr = row["mean_adr"]
        lead = row["mean_lead_time"]
        nights = row["mean_total_nights"]
        wknd = row["mean_weekend_nights"]
        wkdy = row["mean_week_nights"]
        adults = row["mean_adults"]
        children = row["mean_children"]
        rep_pct = row["repeated_guest_pct"]
        top_dep = row["top_deposit_type"]
        top_seg = row["top_market_segment"]
        top_cust = row["top_customer_type"]

        if rep_pct >= 30.0:
            base_name = "Repeat & Loyal Guests"
        elif top_dep == "Non Refund" and row["top_deposit_type_pct"] >= 50.0:
            base_name = "Non-Refundable Advance Bookings"
        elif children >= 0.35:
            base_name = "Families with Children"
        elif adults >= 2.3:
            base_name = "Multi-Adult Group Rooms"
        elif adults <= 1.15:
            base_name = "Solo Travelers"
        elif lead <= min(15.0, overall_lead * 0.35):
            base_name = "Last-Minute Short Stays"
        elif nights >= max(4.2, overall_nights * 1.35):
            base_name = "Extended Multi-Night Stays"
        elif wknd > wkdy:
            base_name = "Weekend Getaway Stays"
        elif wknd <= 0.15 and wkdy >= 1.5:
            base_name = "Weekday-Only Stays"
        elif top_seg in ("Corporate", "Aviation") and row["top_market_segment_pct"] >= 40.0:
            base_name = "Corporate & Direct Business"
        elif top_cust in ("Transient-Party", "Group") and row["top_customer_type_pct"] >= 50.0:
            base_name = "Group & Party Bookings"
        elif adr >= overall_adr * 1.15:
            base_name = "High-ADR Urban Travelers"
        elif adr <= overall_adr * 0.85:
            base_name = "Budget Short-Stay Bookings"
        else:
            base_name = f"Standard {top_seg} Travelers"

        final_name = base_name
        if final_name in used_names:
            candidate = f"{base_name} ({top_seg})"
            if candidate not in used_names:
                final_name = candidate
            else:
                suffix = 2
                while f"{base_name} #{suffix}" in used_names:
                    suffix += 1
                final_name = f"{base_name} #{suffix}"
        used_names.add(final_name)

        desc = (
            f"{row['share_pct']:.1f}% of bookings; avg ADR {adr:.1f}, "
            f"avg lead time {lead:.0f} days, {nights:.1f} nights "
            f"({wknd:.1f} wknd / {wkdy:.1f} wkdy), {adults:.1f} adults; "
            f"predominantly {top_seg} ({row['top_market_segment_pct']:.0f}%), "
            f"{top_dep} ({row['top_deposit_type_pct']:.0f}%), "
            f"{rep_pct:.1f}% repeat guests."
        )
        names.append(final_name)
        descriptions.append(desc)

    out = profiles_df.copy()
    out.insert(1, "segment_name", names)
    out["description"] = descriptions
    return out


def build_cluster_profiles(df_clean, labels):
    """Map cluster IDs back to unscaled H2 attributes (excluding outcome columns)."""
    work = df_clean.copy()
    work["cluster_id"] = np.asarray(labels, dtype=int)
    work["total_nights"] = work["StaysInWeekendNights"] + work["StaysInWeekNights"]
    total_rows = len(work)

    rows = []
    for cid in sorted(work["cluster_id"].unique()):
        sub = work[work["cluster_id"] == cid]
        top_seg, top_seg_pct = _top_category(sub["MarketSegment"])
        top_chan, top_chan_pct = _top_category(sub["DistributionChannel"])
        top_dep, top_dep_pct = _top_category(sub["DepositType"])
        top_cust, top_cust_pct = _top_category(sub["CustomerType"])
        top_meal, _ = _top_category(sub["Meal"])
        top_room, _ = _top_category(sub["ReservedRoomType"])

        rows.append(
            {
                "cluster_id": int(cid),
                "bookings": int(len(sub)),
                "share_pct": round(100.0 * len(sub) / total_rows, 2),
                "mean_adr": round(float(sub["ADR"].mean()), 2),
                "median_adr": round(float(sub["ADR"].median()), 2),
                "mean_lead_time": round(float(sub["LeadTime"].mean()), 1),
                "median_lead_time": round(float(sub["LeadTime"].median()), 1),
                "mean_total_nights": round(float(sub["total_nights"].mean()), 2),
                "mean_weekend_nights": round(
                    float(sub["StaysInWeekendNights"].mean()), 2
                ),
                "mean_week_nights": round(float(sub["StaysInWeekNights"].mean()), 2),
                "mean_adults": round(float(sub["Adults"].mean()), 2),
                "mean_children": round(float(sub["Children"].fillna(0).mean()), 2),
                "repeated_guest_pct": round(
                    100.0 * float(sub["IsRepeatedGuest"].mean()), 2
                ),
                "top_market_segment": top_seg,
                "top_market_segment_pct": round(top_seg_pct, 1),
                "top_distribution_channel": top_chan,
                "top_distribution_channel_pct": round(top_chan_pct, 1),
                "top_deposit_type": top_dep,
                "top_deposit_type_pct": round(top_dep_pct, 1),
                "top_customer_type": top_cust,
                "top_customer_type_pct": round(top_cust_pct, 1),
                "top_meal": top_meal,
                "top_reserved_room": top_room,
            }
        )

    profiles_df = pd.DataFrame(rows)
    return _assign_segment_names(profiles_df)


def select_best_kmeans(sweep_df):
    """Select tuned K-Means config using purely unsupervised balance + quality metrics.

    1. Exclude degenerate solutions with any cluster < MIN_CLUSTER_SHARE_PCT (3%).
    2. Require n_clusters >= 3 so segmentation captures more than a binary split
       (k=2 remains reported in kmeans_sweep.csv and plotted for transparency).
    3. Rank eligible candidates by equal-weight normalized composite score:
       0.5 * norm(silhouette_10k) + 0.5 * norm(-davies_bouldin).
    """
    eligible = sweep_df[
        (sweep_df["min_cluster_pct"] >= MIN_CLUSTER_SHARE_PCT)
        & (sweep_df["n_clusters"] >= 3)
    ].copy()

    if eligible.empty:
        eligible = sweep_df[sweep_df["n_clusters"] >= 3].copy()
    if eligible.empty:
        eligible = sweep_df.copy()

    sil_min, sil_max = eligible["silhouette_10k"].min(), eligible["silhouette_10k"].max()
    dbi_min, dbi_max = eligible["davies_bouldin"].min(), eligible["davies_bouldin"].max()

    sil_span = sil_max - sil_min
    dbi_span = dbi_max - dbi_min

    eligible["norm_silhouette"] = (
        (eligible["silhouette_10k"] - sil_min) / sil_span if sil_span > 1e-12 else 1.0
    )
    eligible["norm_inv_dbi"] = (
        (dbi_max - eligible["davies_bouldin"]) / dbi_span if dbi_span > 1e-12 else 1.0
    )
    eligible["composite_score"] = (
        0.5 * eligible["norm_silhouette"] + 0.5 * eligible["norm_inv_dbi"]
    )

    eligible = eligible.sort_values(
        by=["composite_score", "silhouette_10k", "calinski_harabasz"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    best_row = eligible.iloc[0]

    # Merge composite scores back onto full sweep table for inspection.
    scored_sweep = sweep_df.merge(
        eligible[["n_clusters", "init", "composite_score"]],
        on=["n_clusters", "init"],
        how="left",
    )
    return best_row, scored_sweep


def rebuild_model_comparison(metrics_dir):
    """Build unified model_comparison.csv from available <algo>_metrics.json files."""
    records = []
    for json_name in [
        "kmeans_metrics.json",
        "gmm_metrics.json",
        "hierarchical_metrics.json",
    ]:
        path = metrics_dir / json_name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        model_name = payload["model"]
        for version in ("baseline", "tuned"):
            entry = payload.get(version)
            if not entry:
                continue
            records.append(
                {
                    "algorithm": model_name,
                    "version": version,
                    "params": json.dumps(entry.get("params", {})),
                    "silhouette_10k": round(float(entry["silhouette_10k"]), 4),
                    "davies_bouldin": round(float(entry["davies_bouldin"]), 4),
                    "calinski_harabasz": round(float(entry["calinski_harabasz"]), 2),
                    "min_cluster_pct": round(
                        float(entry.get("min_cluster_pct", np.nan)), 2
                    ),
                    "fit_time_seconds": round(
                        float(entry.get("fit_time_seconds", np.nan)), 3
                    ),
                }
            )
    comparison_df = pd.DataFrame(records)
    comparison_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    return comparison_df


def plot_elbow_and_metrics(sweep_df, selected_k, output_path):
    """Plot Inertia, Silhouette (10k), and Davies-Bouldin across k=2..10."""
    curve = sweep_df[sweep_df["init"] == "k-means++"].sort_values("n_clusters")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    panels = [
        ("inertia", "Inertia (SSE) - Elbow Curve", "Inertia"),
        ("silhouette_10k", "Silhouette Score (10k sample)", "Silhouette (higher = better)"),
        ("davies_bouldin", "Davies-Bouldin Index", "DBI (lower = better)"),
    ]

    for ax, (col, title, ylabel) in zip(axes, panels):
        ax.plot(curve["n_clusters"], curve[col], marker="o", linewidth=2, color="#1f77b4")
        ax.axvline(3, color="#7f7f7f", linestyle="--", linewidth=1.2, label="Baseline (k=3)")
        ax.axvline(
            selected_k,
            color="#d62728",
            linestyle="-.",
            linewidth=1.5,
            label=f"Tuned (k={selected_k})",
        )
        sel_val = curve.loc[curve["n_clusters"] == selected_k, col]
        if not sel_val.empty:
            ax.scatter([selected_k], [sel_val.iloc[0]], color="#d62728", s=70, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(K_RANGE)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("K-Means Hyperparameter Sweep (init='k-means++', n_init=20)", fontsize=12)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cluster_profiles(profiles_df, output_path):
    """Plot unscaled business profiles for each discovered K-Means cluster."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    labels = [
        f"C{row['cluster_id']}: {row['segment_name']}"
        for _, row in profiles_df.iterrows()
    ]
    x = np.arange(len(labels))
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(labels)))

    panels = [
        ("share_pct", "Cluster Share (%)", "Share of bookings (%)"),
        ("mean_adr", "Mean ADR (EUR)", "Average Daily Rate"),
        ("mean_lead_time", "Mean Lead Time (days)", "Days before arrival"),
        ("mean_total_nights", "Mean Total Stay (nights)", "Nights per booking"),
    ]

    for ax, (col, title, ylabel) in zip(axes.flat, panels):
        bars = ax.bar(x, profiles_df[col], color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, profiles_df[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Tuned K-Means Segment Profiles (Unscaled H2 Attributes)", fontsize=12)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_clean, X_raw, rule_summary = load_clustering_data()
    preprocessor = build_clustering_preprocessor()
    X_prepared = preprocessor.fit_transform(X_raw)
    sample_idx = get_silhouette_sample_indices(len(X_prepared), random_state=RANDOM_STATE)

    # 1. Baseline K-Means (k=3, n_init=10)
    t0 = time.perf_counter()
    baseline_km = KMeans(
        n_clusters=3,
        init="k-means++",
        n_init=10,
        random_state=RANDOM_STATE,
    )
    baseline_labels = baseline_km.fit_predict(X_prepared)
    baseline_time = time.perf_counter() - t0
    baseline_metrics = evaluate_clustering(X_prepared, baseline_labels, sample_idx)
    baseline_metrics["inertia"] = float(baseline_km.inertia_)
    baseline_metrics["fit_time_seconds"] = round(baseline_time, 3)

    print("Baseline K-Means (k=3):")
    print(
        f"  silhouette_10k={baseline_metrics['silhouette_10k']:.4f}, "
        f"davies_bouldin={baseline_metrics['davies_bouldin']:.4f}, "
        f"calinski_harabasz={baseline_metrics['calinski_harabasz']:.2f}"
    )

    # 2. Hyperparameter sweep across k=2..10 and init in ['k-means++', 'random']
    sweep_rows = []
    for init_method in INIT_OPTIONS:
        for k in K_RANGE:
            t_start = time.perf_counter()
            km = KMeans(
                n_clusters=k,
                init=init_method,
                n_init=TUNING_N_INIT,
                max_iter=TUNING_MAX_ITER,
                random_state=RANDOM_STATE,
            )
            labels = km.fit_predict(X_prepared)
            elapsed = time.perf_counter() - t_start
            m = evaluate_clustering(X_prepared, labels, sample_idx)
            sweep_rows.append(
                {
                    "n_clusters": int(k),
                    "init": init_method,
                    "n_init": TUNING_N_INIT,
                    "max_iter": TUNING_MAX_ITER,
                    "inertia": round(float(km.inertia_), 2),
                    "silhouette_10k": round(m["silhouette_10k"], 4),
                    "davies_bouldin": round(m["davies_bouldin"], 4),
                    "calinski_harabasz": round(m["calinski_harabasz"], 2),
                    "min_cluster_size": m["min_cluster_size"],
                    "min_cluster_pct": round(m["min_cluster_pct"], 2),
                    "max_cluster_pct": round(m["max_cluster_pct"], 2),
                    "fit_time_seconds": round(elapsed, 3),
                }
            )

    sweep_df = pd.DataFrame(sweep_rows)
    best_row, scored_sweep_df = select_best_kmeans(sweep_df)
    scored_sweep_df.to_csv(METRICS_DIR / "kmeans_sweep.csv", index=False)

    best_k = int(best_row["n_clusters"])
    best_init = str(best_row["init"])

    # Fit final baseline & tuned Pipeline objects cleanly on X_raw.
    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(build_clustering_preprocessor())),
            (
                "model",
                KMeans(
                    n_clusters=3,
                    init="k-means++",
                    n_init=10,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    baseline_pipeline.fit(X_raw)

    tuned_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(build_clustering_preprocessor())),
            (
                "model",
                KMeans(
                    n_clusters=best_k,
                    init=best_init,
                    n_init=TUNING_N_INIT,
                    max_iter=TUNING_MAX_ITER,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    t_final = time.perf_counter()
    tuned_labels = tuned_pipeline.fit_predict(X_raw)
    tuned_time = time.perf_counter() - t_final

    X_tuned_prepared = tuned_pipeline.named_steps["preprocessor"].transform(X_raw)
    tuned_metrics = evaluate_clustering(X_tuned_prepared, tuned_labels, sample_idx)
    tuned_metrics["inertia"] = float(tuned_pipeline.named_steps["model"].inertia_)
    tuned_metrics["fit_time_seconds"] = round(tuned_time, 3)

    print(f"\nTuned K-Means (k={best_k}, init='{best_init}'):")
    print(
        f"  silhouette_10k={tuned_metrics['silhouette_10k']:.4f}, "
        f"davies_bouldin={tuned_metrics['davies_bouldin']:.4f}, "
        f"calinski_harabasz={tuned_metrics['calinski_harabasz']:.2f}, "
        f"min_cluster_pct={tuned_metrics['min_cluster_pct']:.2f}%"
    )

    # 3. Unscaled real-world cluster profiles
    profiles_df = build_cluster_profiles(df_clean, tuned_labels)
    profiles_df.to_csv(METRICS_DIR / "kmeans_cluster_profiles.csv", index=False)
    print("\nCluster profiles:")
    print(
        profiles_df[
            [
                "cluster_id",
                "segment_name",
                "bookings",
                "share_pct",
                "mean_adr",
                "mean_lead_time",
                "mean_total_nights",
                "top_market_segment",
                "top_deposit_type",
            ]
        ].to_string(index=False)
    )

    # 4. Save search space documentation & shared-contract JSON
    pd.DataFrame(
        [
            {
                "algorithm": "KMeans",
                "hyperparameter": "n_clusters",
                "search_space": "2, 3, 4, 5, 6, 7, 8, 9, 10",
                "best_value": str(best_k),
            },
            {
                "algorithm": "KMeans",
                "hyperparameter": "init",
                "search_space": "k-means++, random",
                "best_value": best_init,
            },
            {
                "algorithm": "KMeans",
                "hyperparameter": "n_init",
                "search_space": "fixed 20 for tuning (10 for baseline)",
                "best_value": str(TUNING_N_INIT),
            },
            {
                "algorithm": "KMeans",
                "hyperparameter": "max_iter",
                "search_space": "fixed 500",
                "best_value": str(TUNING_MAX_ITER),
            },
        ]
    ).to_csv(METRICS_DIR / "search_spaces.csv", index=False)

    selection_criterion = (
        "Unsupervised selection among k in [3..10] with min_cluster_pct >= 3.0% "
        "maximizing equal-weight composite score: 0.5 * norm(silhouette_10k) + "
        "0.5 * norm(-davies_bouldin); k=2 reported in sweep for comparison."
    )

    kmeans_json = {
        "model": "KMeans",
        "baseline": {
            "params": {"n_clusters": 3, "init": "k-means++", "n_init": 10},
            "silhouette_10k": round(baseline_metrics["silhouette_10k"], 4),
            "davies_bouldin": round(baseline_metrics["davies_bouldin"], 4),
            "calinski_harabasz": round(baseline_metrics["calinski_harabasz"], 2),
            "min_cluster_pct": round(baseline_metrics["min_cluster_pct"], 2),
            "fit_time_seconds": baseline_metrics["fit_time_seconds"],
        },
        "tuned": {
            "params": {
                "n_clusters": best_k,
                "init": best_init,
                "n_init": TUNING_N_INIT,
                "max_iter": TUNING_MAX_ITER,
            },
            "silhouette_10k": round(tuned_metrics["silhouette_10k"], 4),
            "davies_bouldin": round(tuned_metrics["davies_bouldin"], 4),
            "calinski_harabasz": round(tuned_metrics["calinski_harabasz"], 2),
            "min_cluster_pct": round(tuned_metrics["min_cluster_pct"], 2),
            "fit_time_seconds": tuned_metrics["fit_time_seconds"],
        },
        "search_space": {
            "n_clusters": K_RANGE,
            "init": INIT_OPTIONS,
            "n_init": TUNING_N_INIT,
            "max_iter": TUNING_MAX_ITER,
        },
        "selection_criterion": selection_criterion,
        "n_rows": int(len(X_raw)),
        "n_encoded_features": int(X_tuned_prepared.shape[1]),
    }
    (METRICS_DIR / "kmeans_metrics.json").write_text(
        json.dumps(kmeans_json, indent=2), encoding="utf-8"
    )
    rebuild_model_comparison(METRICS_DIR)

    # 5. Save fitted artifacts and metadata
    fitted_preprocessor = tuned_pipeline.named_steps["preprocessor"]
    joblib.dump(fitted_preprocessor, ARTIFACT_DIR / "clustering_preprocessor.joblib")
    joblib.dump(baseline_pipeline, ARTIFACT_DIR / "kmeans_baseline.joblib")
    joblib.dump(tuned_pipeline, ARTIFACT_DIR / "kmeans_tuned.joblib")
    joblib.dump(tuned_pipeline, ARTIFACT_DIR / "clustering_model.joblib")

    cluster_profiles_dict = {}
    for _, row in profiles_df.iterrows():
        cid_key = str(int(row["cluster_id"]))
        cluster_profiles_dict[cid_key] = {
            "segment_name": row["segment_name"],
            "description": row["description"],
            "bookings": int(row["bookings"]),
            "share_pct": float(row["share_pct"]),
            "mean_adr": float(row["mean_adr"]),
            "mean_lead_time": float(row["mean_lead_time"]),
            "mean_total_nights": float(row["mean_total_nights"]),
            "repeated_guest_pct": float(row["repeated_guest_pct"]),
            "top_market_segment": row["top_market_segment"],
            "top_deposit_type": row["top_deposit_type"],
            "top_customer_type": row["top_customer_type"],
        }

    metadata_path = ARTIFACT_DIR / "metadata.json"
    existing_meta = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    metadata = {
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "selected_model": "kmeans_tuned",
        "algorithm": "KMeans",
        "n_clusters": best_k,
        "params": kmeans_json["tuned"]["params"],
        "metrics": kmeans_json["tuned"],
        "baseline_metrics": kmeans_json["baseline"],
        "selection_criterion": selection_criterion,
        "features": CLUSTERING_FEATURES,
        "n_rows": int(len(X_raw)),
        "n_encoded_features": int(X_tuned_prepared.shape[1]),
        "cluster_profiles": cluster_profiles_dict,
        "sklearn_version": sklearn.__version__,
    }
    if "pca" in existing_meta:
        metadata["pca"] = existing_meta["pca"]

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 6. Generate figures
    plot_elbow_and_metrics(
        scored_sweep_df,
        selected_k=best_k,
        output_path=FIGURES_DIR / "kmeans_elbow_metrics.png",
    )
    plot_cluster_profiles(
        profiles_df,
        output_path=FIGURES_DIR / "kmeans_cluster_profiles.png",
    )
    print(f"\nSaved artifacts to: {ARTIFACT_DIR}")
    print(f"Saved metrics to:   {METRICS_DIR}")
    print(f"Saved figures to:   {FIGURES_DIR}")


if __name__ == "__main__":
    main()
