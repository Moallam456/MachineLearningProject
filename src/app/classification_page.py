"""Classification (IsCanceled) page of the Streamlit application.

Everything is read from saved files: result CSVs in
outputs/metrics/classification, figures in outputs/figures/classification
and fitted pipelines in artifacts/classification. The only training this
page can start is the refit of the final models (sidebar button), which
reuses the tuned hyperparameters and validation thresholds and never touches
the test set.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import classification as inference


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "classification"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "classification"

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
COMMANDS = {
    "experiments": "python -m src.classification.run_experiments --model all",
    "final": "python -m src.classification.final_model",
    "plots": "python -m src.evaluation.plot_classification",
}


def read_csv(name):
    path = METRICS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def missing(what, key):
    st.info(f"{what} not found yet. Generate it with:")
    st.code(COMMANDS[key], language="powershell")


def show_figure(name):
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path))
    else:
        missing(f"Figure `{name}`", "plots")


def label(name):
    return LABELS.get(name, name)


def sidebar():
    st.sidebar.subheader("Classification models")
    if inference.artifacts_available():
        metadata = inference.load_metadata()
        selected = metadata["selected_model"]
        st.sidebar.success(
            f"Saved models loaded. Deployed: **{label(selected)}** "
            f"(threshold {metadata['decision_thresholds'][selected]:.2f})"
        )
        st.sidebar.caption(f"Saved on {metadata['created']}")
    else:
        st.sidebar.warning("No saved classification models yet.")

    st.sidebar.caption(
        "Refit the three finalists on train + validation with their tuned "
        "settings and validation thresholds (1-2 minutes). The test set is "
        "not used."
    )
    if st.sidebar.button("Train / refit final models", key="refit_classification"):
        from src.classification.final_model import (
            refit_and_save, select_finalists, validation_threshold_curves,
        )
        from src.preprocessing.classification import load_classification_splits

        with st.spinner("Refitting the classification finalists ..."):
            finalists, thresholds, ranking = select_finalists()
            splits = load_classification_splits()
            validation_threshold_curves(finalists, splits)
            refit_and_save(splits, finalists, thresholds, ranking)
        inference.clear_cache()
        st.sidebar.success("Models refitted and saved.")
        st.rerun()


def tab_predict():
    st.markdown(
        "Enter a booking as it looks **when it is made**. Country and "
        "deposit type are not asked for: they are only reliable after "
        "check-in or cancellation (see *Experiments → leakage*)."
    )
    if not inference.artifacts_available():
        missing("Saved models", "final")
        return

    options = inference.category_options()
    example = inference.EXAMPLE_BOOKING

    def pick(column, help_text=None):
        values = options[column]
        default = str(example[column])
        return st.selectbox(column, values,
                            index=values.index(default) if default in values else 0,
                            help=help_text, key=f"cls_{column}")

    with st.form("cancel_form"):
        left, middle, right = st.columns(3)
        with left:
            arrival = st.date_input("Arrival date", value=date(2017, 8, 10), key="cls_date")
            lead_time = st.number_input("LeadTime (days before arrival)", 0, 750, 30, key="cls_lead")
            weekend = st.number_input("StaysInWeekendNights", 0, 20, 1, key="cls_we")
            week = st.number_input("StaysInWeekNights", 0, 50, 2, key="cls_wk")
            adults = st.number_input("Adults", 0, 10, 2, key="cls_ad")
            children = st.number_input("Children", 0, 10, 0, key="cls_ch")
            babies = st.number_input("Babies", 0, 10, 0, key="cls_ba")
        with middle:
            reserved = pick("ReservedRoomType")
            meal = pick("Meal", "BB bed & breakfast, HB half board, FB full board, SC no meal")
            segment = pick("MarketSegment")
            channel = pick("DistributionChannel")
            customer = pick("CustomerType")
        with right:
            agent = pick("Agent", "Travel agency ID; NULL = no agency")
            company = pick("Company", "Company ID; NULL = no company")
            repeated = st.selectbox("IsRepeatedGuest", [0, 1], key="cls_rep")
            previous_cancel = st.number_input("PreviousCancellations", 0, 30, 0, key="cls_pc")
            previous_ok = st.number_input("PreviousBookingsNotCanceled", 0, 80, 0, key="cls_pok")
        submitted = st.form_submit_button("Predict cancellation", type="primary")

    if not submitted:
        return

    booking = inference.booking_from_form(
        arrival, LeadTime=lead_time, StaysInWeekendNights=weekend,
        StaysInWeekNights=week, Adults=adults, Children=children, Babies=babies,
        IsRepeatedGuest=repeated, PreviousCancellations=previous_cancel,
        PreviousBookingsNotCanceled=previous_ok, Meal=meal,
        MarketSegment=segment, DistributionChannel=channel,
        ReservedRoomType=reserved, CustomerType=customer, Agent=agent,
        Company=company,
    )

    results = inference.predict_cancellation_all(booking)
    deployed = results[0]
    verdict = "Likely to CANCEL" if deployed["will_cancel"] else "Likely to STAY"
    left, right = st.columns(2)
    left.metric(f"Decision ({label(deployed['model'])}, deployed model)", verdict)
    right.metric("Probability of cancellation", f"{deployed['probability']:.1%}",
                 help=f"Predicts 'cancel' at or above {deployed['threshold']:.2f}, "
                      "the threshold that maximised F1 on validation.")
    st.caption("Other finalists, for comparison:")
    st.dataframe(pd.DataFrame([
        {"Model": label(r["model"]), "P(cancel)": round(r["probability"], 3),
         "Threshold": r["threshold"],
         "Decision": "cancel" if r["will_cancel"] else "stay"}
        for r in results[1:]
    ]), hide_index=True)
    st.caption(
        "On the 2017 test months the deployed model caught 84% of "
        "cancellations; 58% of the bookings it flagged really cancelled."
    )
    with st.expander("Model inputs derived from the form"):
        st.json(booking)


def tab_comparison():
    comparison = read_csv("model_comparison.csv")
    if comparison is None:
        missing("Model comparison results", "experiments")
        return
    st.markdown(
        "Every model was run with **library defaults (baseline)** and after "
        "**hyperparameter tuning**. Selection rule (decided before testing): "
        "highest **validation ROC-AUC** among the tuned models. The decision "
        "threshold of each model is the one that maximises F1 on validation."
    )
    table = comparison[[
        "model", "version", "training_rows", "cv_ROC_AUC_mean", "cv_ROC_AUC_std",
        "validation_ROC_AUC", "validation_PR_AUC", "validation_F1",
        "best_threshold", "validation_F1_at_best_threshold",
        "validation_Precision_at_best_threshold",
        "validation_Recall_at_best_threshold", "train_ROC_AUC", "tuning_seconds",
    ]].copy()
    table["model"] = table["model"].map(label)
    st.dataframe(table.round(3), hide_index=True)
    st.caption("cv_* = 3 time-ordered folds on the training split; validation_* = "
               "Jan-Apr 2017; validation_F1 uses threshold 0.5.")
    show_figure("baseline_vs_tuned_auc.png")


def tab_tuning():
    comparison = read_csv("model_comparison.csv")
    spaces = read_csv("search_spaces.csv")
    if comparison is None or spaces is None:
        missing("Tuning results", "experiments")
        return
    tuned = [m for m in LABELS if m in set(comparison.loc[comparison.version == "tuned", "model"])]
    model = st.selectbox("Model", tuned, format_func=label, key="cls_tuning_model")
    st.markdown("RandomizedSearchCV, optimising ROC-AUC with 3 time-ordered folds "
                "on the training split. Test data is never used for tuning.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Search space**")
        st.dataframe(spaces[spaces.model == model].drop(columns="model"), hide_index=True)
    with right:
        st.markdown("**Best configuration found**")
        best_file = METRICS_DIR / "tuning" / f"{model}_best_params.json"
        if best_file.exists():
            st.json(json.loads(best_file.read_text()))
    rows = comparison[comparison.model == model].set_index("version")
    if {"baseline", "tuned"} <= set(rows.index):
        delta = rows.loc["tuned", "validation_ROC_AUC"] - rows.loc["baseline", "validation_ROC_AUC"]
        st.metric("Validation ROC-AUC after tuning",
                  f"{rows.loc['tuned', 'validation_ROC_AUC']:.3f}",
                  delta=f"{delta:+.3f} vs baseline")
    trials_file = METRICS_DIR / "tuning" / f"{model}_search_trials.csv"
    if trials_file.exists():
        st.markdown("**All configurations tried** (best first)")
        trials = pd.read_csv(trials_file)
        trials.columns = [c.replace("param_model__", "") for c in trials.columns]
        st.dataframe(trials.round(4), hide_index=True)


def tab_final():
    if not inference.artifacts_available():
        missing("Saved models", "final")
        return
    metadata = inference.load_metadata()
    selected = metadata["selected_model"]
    st.markdown(
        f"**Deployed model:** {label(selected)} "
        f"(threshold {metadata['decision_thresholds'][selected]:.2f})  \n"
        f"**Selection rule:** {metadata['selection_rule']}  \n"
        f"**Threshold rule:** {metadata['threshold_rule']}  \n"
        f"**Trained on:** {metadata['trained_on']}"
    )
    info = read_csv("final_models_info.csv")
    if info is not None:
        st.markdown("**Finalists: threshold, size and speed**")
        info["model"] = info["model"].map(label)
        st.dataframe(info.round(3), hide_index=True)
    show_figure("validation_threshold_curve.png")

    test = read_csv("final_test_results.csv")
    if test is None:
        st.info("The test set has not been evaluated yet. This is run once, from "
                "the command line, after all decisions are final:")
        st.code("python -m src.classification.final_model --evaluate-test",
                language="powershell")
    else:
        st.markdown("**Test split (May-Aug 2017), evaluated once**")
        test["model"] = test["model"].map(label)
        st.dataframe(test.round(3), hide_index=True)
        st.caption("threshold_used = 'chosen' (validation threshold) or '0.5'.")
        show_figure("test_roc_pr_curves.png")
        left, right = st.columns(2)
        with left:
            show_figure("test_confusion_matrix.png")
        with right:
            show_figure("feature_importance.png")
    with st.expander("Saved metadata"):
        st.json(metadata)


def tab_experiments():
    st.markdown("#### Leakage audit: columns not used as inputs")
    excluded = read_csv("excluded_columns.csv")
    if excluded is not None:
        st.dataframe(excluded, hide_index=True)
    st.markdown("#### What leaked columns and a random split would add")
    leakage = read_csv("leakage_experiment.csv")
    if leakage is None:
        st.code("python -m src.classification.leakage_experiment", language="powershell")
    else:
        st.dataframe(leakage.round(3), hide_index=True)
        show_figure("leakage_experiment.png")
    st.markdown("#### PCA and LDA")
    pca = read_csv("pca_lda_comparison.csv")
    if pca is None:
        st.code("python -m src.classification.pca_lda_experiment", language="powershell")
    else:
        pca["model"] = pca["model"].map(label)
        st.dataframe(pca.round(3), hide_index=True)
        left, right = st.columns(2)
        with left:
            show_figure("pca_lda_comparison.png")
        with right:
            show_figure("pca_explained_variance.png")


def render():
    sidebar()
    st.title("Cancellation classification")
    st.caption("Predicting whether a City Hotel booking will be cancelled, at the "
               "moment it is made.")
    tabs = st.tabs(["Predict cancellation", "Model comparison", "Tuning",
                    "Final model & test", "Experiments"])
    with tabs[0]:
        tab_predict()
    with tabs[1]:
        tab_comparison()
    with tabs[2]:
        tab_tuning()
    with tabs[3]:
        tab_final()
    with tabs[4]:
        tab_experiments()
