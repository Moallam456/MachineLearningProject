"""Clustering page of the Streamlit application.

Everything shown here is read from saved files: result CSVs/JSON in
outputs/metrics/clustering, figures in outputs/figures/clustering, and fitted
pipelines in artifacts/clustering. The sidebar button can regenerate the
Track A preprocessing, K-Means tuning, and PCA artifacts locally.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import clustering as inference


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "clustering"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "clustering"

COMMANDS = {
    "preprocess": "python -m src.preprocessing.clustering",
    "kmeans": "python -m src.clustering.kmeans_experiment",
    "pca": "python -m src.clustering.pca_analysis",
    "gmm": "python -m src.clustering.gmm_experiment",
    "hierarchical": "python -m src.clustering.hierarchical_experiment",
    "compare": "python -m src.clustering.compare_and_profile",
}

# Which script produces a figure, by file-name prefix (default: kmeans).
FIGURE_COMMANDS = {
    "pca_": "pca",
    "gmm_": "gmm",
    "hierarchical_": "hierarchical",
    "clustering_comparison": "compare",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def read_csv(name):
    path = METRICS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def read_json(name):
    path = METRICS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def missing(what, command_key):
    st.info(f"{what} not found yet. Generate it with:")
    st.code(COMMANDS[command_key], language="powershell")


def show_figure(name, caption=None):
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        cmd_key = next(
            (key for prefix, key in FIGURE_COMMANDS.items() if name.startswith(prefix)),
            "kmeans",
        )
        missing(f"Figure `{name}`", cmd_key)


# ---------------------------------------------------------------------------
# Sidebar: artifact status and refit
# ---------------------------------------------------------------------------

def sidebar():
    st.sidebar.subheader("Clustering models")
    if inference.artifacts_available():
        metadata = inference.load_metadata()
        metrics = metadata.get("metrics", {})
        st.sidebar.success(
            f"Saved model loaded: **{metadata.get('algorithm', 'KMeans')} "
            f"(k={metadata.get('n_clusters', '?')})**"
        )
        if metrics:
            st.sidebar.caption(
                f"Silhouette (10k): {metrics.get('silhouette_10k', 0):.4f} | "
                f"DBI: {metrics.get('davies_bouldin', 0):.4f}"
            )
        st.sidebar.caption(f"Saved on {metadata.get('created', 'unknown')}")
    else:
        st.sidebar.warning("No saved clustering artifacts yet.")

    st.sidebar.caption(
        "Regenerate Track A preprocessing, K-Means baseline/tuning, and PCA "
        "artifacts locally (takes ~30-60 seconds)."
    )
    if st.sidebar.button("Run / refit clustering pipeline"):
        from src.clustering import kmeans_experiment, pca_analysis
        from src.preprocessing import clustering as prep_clustering

        with st.spinner("Running preprocessing, K-Means sweep, and PCA ..."):
            prep_clustering.main()
            kmeans_experiment.main()
            pca_analysis.main()
        inference.clear_cache()
        st.sidebar.success("Clustering artifacts regenerated.")
        st.rerun()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def tab_predict():
    st.markdown(
        "Enter a booking as it appears **at booking creation** to assign it to "
        "a discovered City Hotel customer segment using the saved preprocessing "
        "and clustering pipeline."
    )
    if not inference.artifacts_available():
        missing("Saved clustering artifacts", "kmeans")
        return

    options = inference.category_options()
    example = inference.EXAMPLE_BOOKING

    def pick(column, help_text=None):
        values = options[column]
        default = str(example[column])
        index = values.index(default) if default in values else 0
        return st.selectbox(column, values, index=index, help=help_text)

    with st.form("clustering_form"):
        left, middle, right = st.columns(3)
        with left:
            arrival = st.date_input("Arrival date", value=date(2017, 8, 10))
            lead_time = st.number_input("LeadTime (days before arrival)", 0, 750, 30)
            adr = st.number_input("ADR (EUR per night)", 0.0, 1000.0, 125.0, step=5.0)
            weekend = st.number_input("StaysInWeekendNights", 0, 20, 1)
            week = st.number_input("StaysInWeekNights", 0, 50, 2)
            adults = st.number_input("Adults", 0, 10, 2)
        with middle:
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)
            reserved = pick("ReservedRoomType")
            meal = pick(
                "Meal",
                "BB bed & breakfast, HB half board, FB full board, SC no meal",
            )
            segment = pick("MarketSegment")
            channel = pick("DistributionChannel")
        with right:
            deposit = pick("DepositType")
            customer = pick("CustomerType")
            repeated = st.selectbox("IsRepeatedGuest", [0, 1])
            previous_cancel = st.number_input("PreviousCancellations", 0, 30, 0)
            previous_ok = st.number_input("PreviousBookingsNotCanceled", 0, 80, 0)

        submitted = st.form_submit_button("Assign Segment", type="primary")

    if not submitted:
        return

    if weekend + week == 0:
        st.warning("A booking normally needs at least one night.")
    if adults + children + babies == 0:
        st.warning("The booking has no guests.")

    booking = inference.booking_from_form(
        arrival,
        LeadTime=lead_time,
        ADR=adr,
        StaysInWeekendNights=weekend,
        StaysInWeekNights=week,
        Adults=adults,
        Children=children,
        Babies=babies,
        IsRepeatedGuest=repeated,
        PreviousCancellations=previous_cancel,
        PreviousBookingsNotCanceled=previous_ok,
        Meal=meal,
        MarketSegment=segment,
        DistributionChannel=channel,
        ReservedRoomType=reserved,
        DepositType=deposit,
        CustomerType=customer,
    )

    result = inference.predict_cluster(booking)
    profile = result.get("profile", {})

    st.success(
        f"**Assigned Segment:** Cluster {result['cluster_id']} — "
        f"{result['segment_name']}"
    )
    if result["segment_description"]:
        st.caption(result["segment_description"])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Segment share", f"{profile.get('share_pct', 0):.1f}%")
    col2.metric("Segment mean ADR", f"{profile.get('mean_adr', 0):.2f} EUR")
    col3.metric("Segment mean lead time", f"{profile.get('mean_lead_time', 0):.1f} d")
    col4.metric("Segment mean stay", f"{profile.get('mean_total_nights', 0):.2f} nights")

    if result["pca_coords"] is not None:
        st.info(
            f"**2D PCA coordinates:** PC1 = `{result['pca_coords'][0]:.4f}`, "
            f"PC2 = `{result['pca_coords'][1]:.4f}`"
        )

    if result["distances"]:
        st.markdown("**Euclidean distance to each cluster centroid (standardized space)**")
        dist_df = pd.DataFrame(
            [
                {"Cluster": label, "Distance": val}
                for label, val in result["distances"].items()
            ]
        ).sort_values("Distance")
        st.dataframe(dist_df, hide_index=True)


def tab_comparison():
    st.markdown(
        "All clustering algorithms follow the shared evaluation contract: "
        "`random_state=42`, Silhouette Score on a fixed 10,000-row sample, "
        "and Davies-Bouldin & Calinski-Harabasz indices on the prepared matrix. "
        "K-Means and GMM are fitted and scored on all 53,042 rows; Agglomerative "
        "clustering only on the 10,000-row sample (O(N²) memory), so the "
        "like-for-like table further down scores all six models on that sample."
    )

    # Rebuild dynamically if Track B JSON files are present alongside Track A.
    records = []
    for json_name in [
        "kmeans_metrics.json",
        "gmm_metrics.json",
        "hierarchical_metrics.json",
    ]:
        payload = read_json(json_name)
        if not payload:
            continue
        for version in ("baseline", "tuned"):
            entry = payload.get(version)
            if not entry:
                continue
            records.append(
                {
                    "algorithm": payload["model"],
                    "version": version,
                    "params": json.dumps(entry.get("params", {})),
                    "silhouette_10k": entry.get("silhouette_10k"),
                    "davies_bouldin": entry.get("davies_bouldin"),
                    "calinski_harabasz": entry.get("calinski_harabasz"),
                    "min_cluster_pct": entry.get("min_cluster_pct"),
                    "fit_time_seconds": entry.get("fit_time_seconds"),
                }
            )

    if records:
        comp_df = pd.DataFrame(records)
        st.dataframe(comp_df.round(4), hide_index=True)
    else:
        comp_csv = read_csv("model_comparison.csv")
        if comp_csv is None:
            missing("Model comparison results", "kmeans")
            return
        st.dataframe(comp_csv.round(4), hide_index=True)

    missing_algos = [
        name
        for name, fname in [
            ("GMM", "gmm_metrics.json"),
            ("Agglomerative Hierarchical", "hierarchical_metrics.json"),
        ]
        if not (METRICS_DIR / fname).exists()
    ]
    if missing_algos:
        st.caption(
            f"Waiting for Track B metrics JSONs ({', '.join(missing_algos)}); "
            "they will appear here automatically once added to "
            "`outputs/metrics/clustering/`."
        )

    st.markdown("#### Like-for-like comparison on the same 10,000 rows")
    fair = read_csv("fair_comparison_10k.csv")
    if fair is None:
        missing("Like-for-like comparison", "compare")
        return
    st.dataframe(fair.round(4), hide_index=True)
    show_figure("clustering_comparison_10k.png")

    agreement = read_csv("partition_agreement_10k.csv")
    if agreement is not None:
        st.markdown(
            "**Agreement between the tuned groupings** (Adjusted Rand Index: "
            "1 = identical, about 0 = no more than chance)"
        )
        st.dataframe(agreement.set_index(agreement.columns[0]).round(4))

    selection = read_json("clustering_selection.json")
    if selection is not None:
        st.markdown("#### Deployed model")
        st.success(f"Deployed algorithm: **{selection['deployed_algorithm']}**")
        st.markdown(f"**Rule:** {selection['deployment_rule']}")
        st.json(selection["checks"])
        if not selection.get("refits_reproduced", True):
            st.warning(
                "Some refits did not reproduce their saved metrics; re-run the "
                "experiment scripts."
            )


def _baseline_vs_tuned(payload, param_keys):
    """Metric cards for baseline vs tuned, shared by the Track B tuning tabs."""
    base, tuned = payload["baseline"], payload["tuned"]
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Selected configuration",
        ", ".join(str(tuned["params"][k]) for k in param_keys),
    )
    c2.metric(
        "Silhouette (10k sample)",
        f"{tuned['silhouette_10k']:.4f}",
        delta=f"{tuned['silhouette_10k'] - base['silhouette_10k']:+.4f} vs baseline",
    )
    c3.metric(
        "Davies-Bouldin Index",
        f"{tuned['davies_bouldin']:.4f}",
        delta=f"{tuned['davies_bouldin'] - base['davies_bouldin']:+.4f} vs baseline",
        delta_color="inverse",
    )


def _search_space_table(algorithm):
    spaces = read_csv("search_spaces.csv")
    if spaces is not None:
        rows = spaces[spaces["algorithm"] == algorithm]
        if not rows.empty:
            st.markdown("**Search space**")
            st.dataframe(rows, hide_index=True)


def tab_gmm_tuning():
    gmm = read_json("gmm_metrics.json")
    sweep = read_csv("gmm_sweep.csv")
    if gmm is None or sweep is None:
        missing("GMM tuning results", "gmm")
        return

    st.markdown(f"**Selection criterion:** {gmm.get('selection_criterion', '')}")
    _baseline_vs_tuned(gmm, ["n_components", "covariance_type"])
    st.caption(
        f"BIC: baseline {gmm['baseline']['bic']:,.0f} → tuned "
        f"{gmm['tuned']['bic']:,.0f} (lower is better)."
    )
    _search_space_table("GMM")
    show_figure("gmm_bic_aic.png")
    st.caption(
        "Hollow markers fail the 3% minimum cluster share rule. BIC keeps "
        "falling as components are added because most of the 43 features are "
        "0/1 columns, so the share rule is what stops BIC from choosing many "
        "tiny clusters."
    )

    st.markdown("**All configurations evaluated (n_components × covariance_type)**")
    st.dataframe(sweep.round(4), hide_index=True)


def tab_hierarchical_tuning():
    hier = read_json("hierarchical_metrics.json")
    sweep = read_csv("hierarchical_sweep.csv")
    if hier is None or sweep is None:
        missing("Hierarchical tuning results", "hierarchical")
        return

    st.markdown(f"**Selection criterion:** {hier.get('selection_criterion', '')}")
    st.caption(hier.get("evaluation_data", ""))
    _baseline_vs_tuned(hier, ["n_clusters", "linkage"])
    _search_space_table("Agglomerative")
    show_figure("hierarchical_dendrogram.png")
    st.caption(
        "Truncated Ward dendrogram of the 10,000-row sample. Complete and "
        "average linkage reach high silhouette scores only by splitting off "
        "clusters of 1-2 bookings, which the 3% rule rejects. Agglomerative "
        "clustering cannot assign new bookings, so it is analysed but not deployed."
    )

    st.markdown("**All configurations evaluated (n_clusters × linkage)**")
    st.dataframe(sweep.round(4), hide_index=True)


def tab_tuning():
    sweep = read_csv("kmeans_sweep.csv")
    spaces = read_csv("search_spaces.csv")
    km_json = read_json("kmeans_metrics.json")

    if sweep is None or km_json is None:
        missing("K-Means tuning results", "kmeans")
        return

    st.markdown(
        f"**Selection criterion:** {km_json.get('selection_criterion', '')}"
    )

    base = km_json["baseline"]
    tuned = km_json["tuned"]
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Selected k",
        f"k = {tuned['params']['n_clusters']} ({tuned['params']['init']})",
        delta=f"{tuned['params']['n_clusters'] - base['params']['n_clusters']:+d} vs baseline",
    )
    c2.metric(
        "Silhouette (10k sample)",
        f"{tuned['silhouette_10k']:.4f}",
        delta=f"{tuned['silhouette_10k'] - base['silhouette_10k']:+.4f} vs baseline",
    )
    c3.metric(
        "Davies-Bouldin Index",
        f"{tuned['davies_bouldin']:.4f}",
        delta=f"{tuned['davies_bouldin'] - base['davies_bouldin']:+.4f} vs baseline",
        delta_color="inverse",
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Search space**")
        if spaces is not None:
            st.dataframe(spaces, hide_index=True)
    with right:
        st.markdown("**Best configuration found**")
        st.json(tuned["params"])

    show_figure("kmeans_elbow_metrics.png")

    st.markdown("**All configurations evaluated (k=2..10, k-means++ vs random)**")
    st.dataframe(sweep.round(4), hide_index=True)


def tab_profiles():
    # Show the profiles of whichever model is deployed (K-Means unless
    # compare_and_profile.py selected GMM).
    deployed_gmm = (
        inference.artifacts_available()
        and inference.load_metadata().get("algorithm") == "GMM"
    )
    profiles_name = "gmm_cluster_profiles.csv" if deployed_gmm else "kmeans_cluster_profiles.csv"
    profiles = read_csv(profiles_name)
    if profiles is None:
        missing("Cluster profiles", "compare" if deployed_gmm else "kmeans")
        return

    st.markdown(
        "Cluster assignments are mapped back to **unscaled H2 attributes** "
        "(without outcome fields) to interpret each booking segment in real units."
    )

    for _, row in profiles.iterrows():
        st.markdown(
            f"- **Cluster {int(row['cluster_id'])} — {row['segment_name']}** "
            f"({int(row['bookings']):,} bookings, {row['share_pct']:.1f}%): "
            f"{row['description']}"
        )

    if not deployed_gmm:
        show_figure("kmeans_cluster_profiles.png")

    st.markdown("**Full unscaled segment statistics**")
    st.dataframe(profiles.round(2), hide_index=True)


def tab_experiments():
    st.markdown("#### Leakage & feature audit")
    excluded = read_csv("excluded_columns.csv")
    if excluded is not None:
        st.dataframe(excluded, hide_index=True)
    else:
        missing("Excluded columns audit", "preprocess")

    rules = read_csv("row_rules_summary.csv")
    if rules is not None:
        st.markdown("**Row filtering summary (unsupervised cleaning rules)**")
        st.dataframe(rules, hide_index=True)

    st.markdown("#### PCA dimensionality reduction & space comparison")
    pca_comp = read_csv("pca_clustering_comparison.csv")
    if pca_comp is not None:
        st.dataframe(pca_comp.round(4), hide_index=True)
    else:
        missing("PCA comparison table", "pca")

    left, right = st.columns(2)
    with left:
        show_figure("pca_explained_variance.png")
    with right:
        show_figure("pca_2d_clusters.png")

    show_figure("pca_loadings_heatmap.png")


def render():
    sidebar()
    st.title("Customer segmentation (Clustering)")
    st.caption(
        "Unsupervised discovery of City Hotel (H2) booking segments without "
        "cancellation or post-booking outcome leakage."
    )

    tabs = st.tabs([
        "Assign Segment",
        "Model comparison",
        "K-Means tuning",
        "GMM tuning",
        "Hierarchical tuning",
        "Cluster profiles",
        "PCA & leakage audit",
    ])
    with tabs[0]:
        tab_predict()
    with tabs[1]:
        tab_comparison()
    with tabs[2]:
        tab_tuning()
    with tabs[3]:
        tab_gmm_tuning()
    with tabs[4]:
        tab_hierarchical_tuning()
    with tabs[5]:
        tab_profiles()
    with tabs[6]:
        tab_experiments()
