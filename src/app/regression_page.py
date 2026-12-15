"""Regression (ADR) page of the Streamlit application.

Everything shown here is read from saved files: result CSVs in
outputs/metrics/regression, figures in outputs/figures/regression and
fitted pipelines in artifacts/regression. The only training this page can
start is the refit of the final models (button in the sidebar), which
reuses the tuned hyperparameters and never touches the test set.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import regression as inference


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics" / "regression"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "regression"

MODEL_LABELS = {
    "mean_predictor": "Mean predictor",
    "linear_regression": "Linear regression",
    "ridge": "Ridge",
    "knn": "KNN",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "svr": "SVR (RBF)",
}

COMMANDS = {
    "experiments": "python -m src.regression.run_experiments --model all",
    "final": "python -m src.regression.final_model",
    "plots": "python -m src.evaluation.plot_regression_m2",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def read_csv(name):
    path = METRICS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def missing(what, command_key):
    st.info(f"{what} not found yet. Generate it with:")
    st.code(COMMANDS[command_key], language="powershell")


def show_figure(name, caption=None):
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        missing(f"Figure `{name}`", "plots")


def label(name):
    return MODEL_LABELS.get(name, name)


# ---------------------------------------------------------------------------
# Sidebar: artifact status and refit
# ---------------------------------------------------------------------------

def sidebar():
    st.sidebar.subheader("Regression models")
    if inference.artifacts_available():
        metadata = inference.load_metadata()
        st.sidebar.success(
            f"Saved models loaded. Deployed: "
            f"**{label(metadata['selected_model'])}**"
        )
        st.sidebar.caption(f"Saved on {metadata['created']}")
    else:
        st.sidebar.warning("No saved regression models yet.")

    st.sidebar.caption(
        "Refit the three finalists on train + validation with their tuned "
        "settings (about a minute). The test set is not used."
    )
    if st.sidebar.button("Train / refit final models"):
        from src.preprocessing.regression import load_regression_splits
        from src.regression.final_model import refit_and_save

        with st.spinner("Refitting Random Forest, XGBoost and SVR ..."):
            splits, _ = load_regression_splits()
            refit_and_save(splits)
        inference.clear_cache()
        st.sidebar.success("Models refitted and saved.")
        st.rerun()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def tab_predict():
    st.markdown(
        "Enter a booking as it looks **when it is made**. Only fields known "
        "at that moment are asked for (see *Experiments → leakage audit*)."
    )
    if not inference.artifacts_available():
        missing("Saved models", "final")
        return

    options = inference.category_options()
    example = inference.EXAMPLE_BOOKING

    def pick(column, help_text=None):
        values = options[column]
        default = str(example[column])
        index = values.index(default) if default in values else 0
        return st.selectbox(column, values, index=index, help=help_text)

    with st.form("adr_form"):
        left, middle, right = st.columns(3)
        with left:
            arrival = st.date_input("Arrival date", value=date(2017, 8, 10))
            lead_time = st.number_input(
                "LeadTime (days before arrival)", 0, 750, 30)
            weekend = st.number_input("StaysInWeekendNights", 0, 20, 1)
            week = st.number_input("StaysInWeekNights", 0, 50, 2)
            adults = st.number_input("Adults", 0, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)
        with middle:
            reserved = pick("ReservedRoomType")
            meal = pick("Meal", "BB bed & breakfast, HB half board, "
                                "FB full board, SC no meal")
            segment = pick("MarketSegment")
            channel = pick("DistributionChannel")
            deposit = pick("DepositType")
            customer = pick("CustomerType")
        with right:
            country = pick("Country", "ISO country code")
            agent = pick("Agent", "Travel agency ID; NULL = no agency")
            company = pick("Company", "Company ID; NULL = no company")
            repeated = st.selectbox("IsRepeatedGuest", [0, 1])
            previous_cancel = st.number_input("PreviousCancellations", 0, 30, 0)
            previous_ok = st.number_input(
                "PreviousBookingsNotCanceled", 0, 80, 0)

        submitted = st.form_submit_button("Predict ADR", type="primary")

    if not submitted:
        return

    booking = inference.booking_from_form(
        arrival,
        LeadTime=lead_time, StaysInWeekendNights=weekend,
        StaysInWeekNights=week, Adults=adults, Children=children,
        Babies=babies, IsRepeatedGuest=repeated,
        PreviousCancellations=previous_cancel,
        PreviousBookingsNotCanceled=previous_ok, Meal=meal, Country=country,
        MarketSegment=segment, DistributionChannel=channel,
        ReservedRoomType=reserved, DepositType=deposit,
        CustomerType=customer, Agent=agent, Company=company,
    )

    if weekend + week == 0:
        st.warning("A booking needs at least one night; ADR is a "
                   "per-night rate.")
    if adults + children + babies == 0:
        st.warning("The booking has no guests.")

    predictions = inference.predict_adr_all(booking)
    selected = inference.load_metadata()["selected_model"]

    st.metric(f"Predicted ADR ({label(selected)}, deployed model)",
              f"{predictions[selected]:.2f}")
    others = pd.DataFrame(
        [{"Model": label(name), "Predicted ADR": round(value, 2)}
         for name, value in predictions.items() if name != selected]
    )
    st.caption("Other finalists, for comparison:")
    st.dataframe(others, hide_index=True)
    st.caption(
        "On the 2017 test months the deployed model predicted about 18 "
        "below actual prices on average (price level rose over time). "
        "See *Final model & test*."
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
        "lowest **validation MAE** among the tuned models."
    )
    table = comparison[[
        "model", "version", "training_rows", "cv_MAE_mean", "cv_MAE_std",
        "validation_MAE", "validation_RMSE", "validation_R2", "train_MAE",
        "fit_seconds", "tuning_seconds",
    ]].copy()
    table["model"] = table["model"].map(label)
    st.dataframe(table.round(3), hide_index=True)
    st.caption(
        "cv_* = 3 time-ordered folds on the training split (Jul-Dec 2016 "
        "validation blocks); validation_* = Jan-Apr 2017; errors in ADR "
        "units."
    )
    show_figure("baseline_vs_tuned_mae.png")


def tab_tuning():
    comparison = read_csv("model_comparison.csv")
    spaces = read_csv("search_spaces.csv")
    if comparison is None or spaces is None:
        missing("Tuning results", "experiments")
        return

    tuned = [m for m in MODEL_LABELS
             if m in set(comparison.loc[comparison.version == "tuned", "model"])]
    model = st.selectbox("Model", tuned, format_func=label)

    st.markdown(
        "RandomizedSearchCV, optimising MAE with 3 time-ordered folds on "
        "the training split. Test data is never used for tuning."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Search space**")
        st.dataframe(spaces[spaces.model == model]
                     .drop(columns="model"), hide_index=True)
    with right:
        st.markdown("**Best configuration found**")
        best_file = METRICS_DIR / "tuning" / f"{model}_best_params.json"
        if best_file.exists():
            st.json(json.loads(best_file.read_text()))

    rows = comparison[comparison.model == model].set_index("version")
    if {"baseline", "tuned"} <= set(rows.index):
        delta = (rows.loc["tuned", "validation_MAE"]
                 - rows.loc["baseline", "validation_MAE"])
        st.metric("Validation MAE after tuning",
                  f"{rows.loc['tuned', 'validation_MAE']:.2f}",
                  delta=f"{delta:+.2f} vs baseline", delta_color="inverse")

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
    st.markdown(
        f"**Deployed model:** {label(metadata['selected_model'])}  \n"
        f"**Selection rule:** {metadata['selection_rule']}  \n"
        f"**Trained on:** {metadata['trained_on']}  \n"
        f"**Rows used:** {metadata['target_rules']}"
    )

    info = read_csv("final_models_info.csv")
    if info is not None:
        st.markdown("**Finalists: size and speed**")
        info = info.drop(columns="hyperparameters")
        info["model"] = info["model"].map(label)
        st.dataframe(info.round(3), hide_index=True)

    test = read_csv("final_test_results.csv")
    if test is None:
        st.info("The test set has not been evaluated yet. This is run once, "
                "from the command line, after all decisions are final:")
        st.code("python -m src.regression.final_model --evaluate-test",
                language="powershell")
    else:
        st.markdown("**Test split (May-Aug 2017), evaluated once**")
        test["model"] = test["model"].map(label)
        st.dataframe(test.round(3), hide_index=True)
        st.caption("mean_error < 0: predictions are too low on average. "
                   "2017 prices were higher than anything in the training "
                   "period (price drift).")
        left, right = st.columns(2)
        with left:
            show_figure("test_predicted_vs_actual.png")
        with right:
            show_figure("test_monthly_level.png")

    show_figure("feature_importance.png")

    with st.expander("Saved metadata"):
        st.json(metadata)


def tab_experiments():
    st.markdown("#### Leakage audit: columns not used as inputs")
    excluded = read_csv("excluded_columns.csv")
    if excluded is not None:
        st.dataframe(excluded, hide_index=True)
    rules = read_csv("row_rules_summary.csv")
    if rules is not None:
        st.markdown("**Rows kept (target definition)**")
        st.dataframe(rules, hide_index=True)

    st.markdown("#### Price trend (D3)")
    trend = read_csv("trend_experiment.csv")
    if trend is None:
        st.code("python -m src.regression.trend_experiment",
                language="powershell")
    else:
        trend["model"] = trend["model"].map(label)
        st.dataframe(trend.round(3), hide_index=True)
        st.caption("A: no time information (used). B: time index input. "
                   "C: detrended target. Validation split only.")

    st.markdown("#### PCA")
    pca = read_csv("pca_comparison.csv")
    if pca is None:
        st.code("python -m src.regression.pca_experiment",
                language="powershell")
    else:
        pca["model"] = pca["model"].map(label)
        st.dataframe(pca.round(3), hide_index=True)
    show_figure("pca_explained_variance.png")


def render():
    sidebar()
    st.title("ADR regression")
    st.caption("Predicting the Average Daily Rate of a City Hotel booking "
               "at the moment it is made.")

    tabs = st.tabs([
        "Predict ADR", "Model comparison", "Tuning",
        "Final model & test", "Experiments",
    ])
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
