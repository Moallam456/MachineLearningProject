# AI handover - CSE382 City Hotel ML project

**How to use this file:** paste it (or attach it) at the start of a session with any AI assistant, then describe your task. It explains the project, the repository, what is already done, and the rules the code must follow. It reflects the regression work (commit `d4deaa8`, 15 Dec 2026) and the Milestone 2 classification work added on 16 Dec 2026.

---

## 1. The project in brief

- **Course:** CSE382 Introduction to Machine Learning. End-to-end project on the **H2 City Hotel** booking dataset (`data/raw/H2.csv`, 79,330 rows, 31 columns). Use H2 only; never merge with H1.
- **Three tasks:** A) Regression of `ADR`; B) Classification of `IsCanceled`; C) Clustering of bookings (unsupervised).
- **Per task:** at least 3 models/algorithms, each reported as **baseline (untuned)** and **tuned/optimised**, with search spaces, optimisation metric and best configuration.
- **Also required:** PCA (and LDA for classification), a **leakage audit** per task, saved preprocessing/model artifacts used for inference, a runnable **GUI or CLI**, a report, README with exact commands, `requirements.txt`, and meaningful GitHub commits from **each member's own account** (grades are individual).
- **Deadline:** 18 Dec 2026 submission; live discussion 18-24 Dec (40% of the grade, individual questions on any part).

## 2. Environment (Windows)

- **Python 3.14** (the team's version; Python 3.15 may lack some package builds). Create the environment in the repo root:
  ```powershell
  py -3.14 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install -r requirements.txt
  ```
- Run every script **from the repository root as a module**: `python -m src.regression.final_model` (not `python src/...`), so `from src....` imports work.
- If `git` is "not recognized" in a terminal opened before Git was installed: `$env:Path += ";C:\Program Files\Git\cmd"` (do not overwrite `$env:Path`, that breaks `.venv`), or restart VS Code.
- Key packages: pandas 3.1, scikit-learn 1.9.1, xgboost 3.4.1, streamlit 1.68.0, matplotlib, joblib.

## 3. Repository layout

```
app.py                         Streamlit entry point (regression + classification pages; clustering placeholder)
requirements.txt
data/raw/H2.csv                original data - never modify
src/data/                      clean_h2.py (shared cleaning), split_h2.py (chronological split)
src/preprocessing/regression.py  regression features, row rules, preprocessor
src/regression/                Milestone 1 GD experiments + Milestone 2 regression pipeline
src/evaluation/                metrics + plotting scripts
src/inference/regression.py    predict_adr() from saved pipelines
src/app/regression_page.py     regression page of the app
src/classification/Trial 1/    Milestone 1 classification (copy; root "Trial 1/" is the main one)
src/clustering/                Milestone 1 K-Means baseline
outputs/metrics/<task>/        result CSVs        outputs/figures/<task>/  figures
artifacts/<task>/              fitted pipelines (*.joblib is git-ignored) + metadata.json
reports/                       report sections (Regression_Report_Sections.docx)
```

**Convention for new work:** put classification code in `src/classification/`, clustering in `src/clustering/`, results in `outputs/metrics/classification/` (or `clustering/`), figures in `outputs/figures/<task>/`, artifacts in `artifacts/<task>/`.

## 4. Shared data facts and helpers

- **Source column names are used unchanged** (e.g. `LeadTime`, `ReservedRoomType`); no renaming.
- `src/data/clean_h2.load_and_clean_h2(path)`: strips text whitespace; `Children="NA"` -> missing (4 rows); `Country="NULL"` -> missing (24 rows); `Agent`/`Company` keep `"NULL"` as a real category ("no agency/company"); parses `ReservationStatusDate`.
- `src/data/split_h2.split_h2(df)`: chronological split by arrival date - train before 2017-01-01, validation Jan-Apr 2017, test May-Aug 2017.
- **25,902 rows (about a third) are exact duplicates**, most likely multi-room group bookings. A chronological split keeps copies in the same partition; a random split would put copies in both train and test (leak).
- **Prices rise over time** (mean ADR 86 in 2015, 103 in 2016, 118 in 2017), so later periods differ from earlier ones (drift).
- `ArrivalDateWeekNumber` in H2: weeks start on **Sunday**, week 1 contains 1 January (`dataset_week_number()` in `src/inference/regression.py` reproduces all rows).
- `RANDOM_STATE = 42` everywhere.

## 5. What the regression task already has (do not redo)

- Prediction point: when the booking is created. 21 inputs (11 numeric, 10 categorical); excluded columns and reasons in `outputs/metrics/regression/excluded_columns.csv`.
- Rows: ADR <= 0 and ADR > 1000 removed (78,121 left); cancelled bookings and duplicates kept.
- Preprocessing: median imputation + `StandardScaler`; `OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist")` -> 219 columns, inside a `Pipeline`.
- CV: 3 expanding-window folds with >= 12 months history (`time_ordered_folds()` in `src/regression/models.py`). Five quarterly folds were rejected: early folds had unseen months and distorted tuning.
- 14 configurations (mean predictor, linear regression; Ridge, KNN, Random Forest, XGBoost, MLP, SVR each baseline + tuned), `RandomizedSearchCV` optimising MAE.
- Deployed: tuned **Random Forest** (validation MAE 13.31; test MAE 22.43, R2 0.423). Test evaluated **once**; `final_model.py` refuses to re-run it without `--force`.
- PCA experiment with Ridge and KNN (this covers "at least two supervised models with and without PCA"); price-trend experiment.
- Commands: see README section "Milestone 2: Regression (ADR)". Report: `reports/Regression_Report_Sections.docx`.

## 5b. What the classification task already has (do not redo)

- Same prediction point and chronological split as regression; all 79,330 rows, no outlier filtering. 19 inputs (regression inputs minus `Country` and `DepositType`); excluded columns and reasons in `outputs/metrics/classification/excluded_columns.csv`.
- 17 configurations (prior predictor; Logistic Regression, Gaussian NB, Decision Tree, Random Forest, XGBoost, KNN, MLP, SVM each baseline + tuned), tuned on ROC-AUC; decision threshold per model chosen on validation by F1.
- Deployed: tuned **XGBoost**, threshold 0.36 (validation ROC-AUC 0.816; test ROC-AUC 0.786, F1 0.684, recall 0.841). Test evaluated **once**; `src/classification/final_model.py` refuses to re-run it without `--force`.
- PCA vs LDA comparison (Logistic Regression, KNN) and a leakage experiment are done. Report: `reports/Classification_Report_Sections.docx`.

**Patterns worth copying for clustering:** `src/regression/models.py` (model registry with baseline + search space per model), `run_experiments.py` (baseline vs tuned loop, saves one CSV per model, rebuilds a comparison table), `final_model.py` (refit, save artifacts + metadata, guarded single test run), `src/inference/regression.py` (load artifacts, predict from a dict), `src/app/regression_page.py` (Streamlit page).

## 6. Adding your page to the app

Create `src/app/classification_page.py` (or `clustering_page.py`):

```python
import streamlit as st

def render():
    st.title("Cancellation classification")
    # load saved artifacts from artifacts/classification/, never retrain on start-up
    # tabs: Predict, Model comparison, Tuning, Final model & test, PCA/LDA
```

Then in `app.py` replace the placeholder line:

```python
from src.app import classification_page
PAGES["Classification (IsCanceled)"] = classification_page.render
```

Run with `streamlit run app.py`. The brief requires the app to: show dataset info and analysis results, train or load saved artifacts, show model comparison and tuning results, predict `ADR` and `IsCanceled` for an entered booking, run or show clustering, and display the selected model with its evaluation. A small "Dataset overview" page (rows, columns, missing values, a few EDA plots) is still missing; whoever has time can add it.

## 7. Leakage: timing of every column

"Known at booking" means the value exists when the booking is created. Anything later is a future value and must be justified or excluded for that task's prediction point.

| Column | Known at booking? | Note |
| --- | --- | --- |
| IsCanceled | No | Classification target; outcome |
| ReservationStatus, ReservationStatusDate | No | Final outcome; **direct leak** for classification |
| AssignedRoomType | No | Set at check-in (upgrades) |
| BookingChanges | No | Counts changes until check-in/cancellation |
| TotalOfSpecialRequests, RequiredCarParkingSpaces | Partly | Final counts; can be added later; bookings that were never fulfilled tend to have fewer, so they can **indirectly encode cancellation** |
| DaysInWaitingList | At confirmation | Only complete when the booking leaves the waiting list |
| ADR | Partly | Final rate; can change with amendments. Regression target |
| LeadTime, arrival date fields, stay nights, guests, Meal, Country, MarketSegment, DistributionChannel, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType, DepositType, Agent, Company, CustomerType | Yes | Stated or in the system at booking (stored as last recorded - a residual risk worth mentioning) |
| ArrivalDateYear | Yes | But values in test may never appear in training (2017) |

**Task-specific notes:**
- **Classification:** done (section 5b). `Country` and `DepositType` were also excluded: the dataset authors say nationality is often only known at check-in, and `DepositType` is computed from payments up to cancellation.
- **Clustering:** never use `IsCanceled`/`ReservationStatus` as inputs or to choose hyperparameters; avoid future fields (`AssignedRoomType`, `BookingChanges`) unless justified. Still required: at least 3 algorithms baseline + optimised with silhouette / Davies-Bouldin, a justified number of clusters, PCA 2-D plot, a dendrogram (a documented sample is allowed), cluster interpretation. Milestone 1 used ordinal encoding for categories (gives fake distances) - one-hot or a mixed-type approach is better.
- **All tasks:** fit every learned step (imputer, scaler, encoder, PCA, LDA) inside a `Pipeline` on training data only; tune with CV on training data only; use the test set once, after all decisions are final.

## 8. Rules for the AI assistant

1. Do not modify regression or classification files (`src/preprocessing/regression.py`, `src/preprocessing/classification.py`, `src/regression/*`, `src/classification/*`, `src/inference/*`, `src/app/regression_page.py`, `src/app/classification_page.py`) unless the user explicitly asks.
2. Never run `final_model --evaluate-test` again for regression or classification; never evaluate any test set repeatedly while choosing features or hyperparameters.
3. Keep Milestone 1 scripts working (they reproduce saved Milestone 1 results); add new files rather than changing old ones' behaviour.
4. Do not commit `*.joblib`/`*.pkl` or `.venv`. Commit result CSVs and figures once final.
5. Explain every decision (features, splits, metrics, hyperparameters) so the student can defend it in the discussion; prefer decisions backed by a quick check on training/validation data.
6. Shared files (`app.py`, `README.md`, `requirements.txt`): pull before editing, change only your section, announce changes to the team.
7. Small, meaningful commits from the student's own GitHub account; never push or publish anything without the student's approval.
