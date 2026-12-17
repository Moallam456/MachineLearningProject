"""Classification models, tuning search spaces and the experiment protocol.

Pipeline for every model: classification preprocessor -> classifier.

Model list (17 configurations):
    Reference (no tuning): prior / majority-class predictor
    Eight families, each as baseline (library defaults) and tuned:
        Logistic Regression, Gaussian Naive Bayes, Decision Tree,
        Random Forest, XGBoost, KNN, MLP, SVM (RBF kernel)

Protocol (decisions C2, C4):
    - Same chronological split and the same 3 time-ordered CV folds as the
      regression task (expanding window, >= 12 months of history).
    - Tuning: RandomizedSearchCV on the training split, optimising ROC-AUC.
    - Model selection: validation ROC-AUC of the tuned models.
    - Decision threshold: chosen on the validation split by maximising F1.
    - The test split is used once, by the final models only.
"""

import json
from pathlib import Path

from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing.classification import build_classification_preprocessor
from src.preprocessing.regression import RANDOM_STATE
from src.regression.models import describe_search_values, time_ordered_folds


OPTIMISATION_METRIC = "roc_auc"

CV_SCORING = {
    "ROC_AUC": "roc_auc",
    "PR_AUC": "average_precision",
    "F1": "f1",
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
}

# SVM training time grows roughly with the square of the rows (and
# probability=True adds an internal 5-fold calibration), so SVM is trained
# and tuned on a fixed random subset of the training split.
SVM_TRAINING_ROWS = 10_000

DEFAULT_TUNING_DIR = (
    Path(__file__).resolve().parents[2]
    / "outputs" / "metrics" / "classification" / "tuning"
)

__all__ = ["time_ordered_folds"]


def make_pipeline(classifier, reduction=None):
    """Preprocessor + classifier in one pipeline (refitted in every fold)."""
    return Pipeline(
        steps=[
            ("preprocessor", build_classification_preprocessor(reduction)),
            ("model", classifier),
        ]
    )


REFERENCE_MODELS = {
    # Always gives the training cancellation rate as the probability, so it
    # predicts "not cancelled" for every booking. ROC-AUC = 0.5 by design.
    "prior_predictor": DummyClassifier(strategy="prior"),
}


def tunable_models():
    """Fresh, unfitted baseline estimators with their search settings."""
    class_weights = [None, "balanced"]
    return {
        "logistic_regression": {
            "baseline": LogisticRegression(
                max_iter=1000, random_state=RANDOM_STATE
            ),
            "search_space": {
                "model__solver": ["liblinear"],
                # scikit-learn >= 1.8 replaces `penalty` with `l1_ratio`:
                # 0.0 = L2 (ridge-style), 1.0 = L1 (lasso-style, can zero
                # out coefficients).
                "model__l1_ratio": [0.0, 1.0],
                "model__C": loguniform(1e-3, 1e2),
                "model__class_weight": class_weights,
            },
            "n_iter": 30,
            "max_train_rows": None,
        },
        "gaussian_nb": {
            "baseline": GaussianNB(),
            "search_space": {
                "model__var_smoothing": loguniform(1e-10, 1.0),
            },
            "n_iter": 20,
            "max_train_rows": None,
        },
        "decision_tree": {
            "baseline": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "search_space": {
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": [4, 6, 8, 10, 12, 15, 20, None],
                "model__min_samples_leaf": randint(1, 201),
                "model__class_weight": class_weights,
            },
            "n_iter": 40,
            "max_train_rows": None,
        },
        "random_forest": {
            "baseline": RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "search_space": {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [None, 10, 20, 30],
                "model__min_samples_leaf": [1, 2, 5, 10, 20],
                "model__max_features": ["sqrt", 0.3, 0.5],
                "model__class_weight": class_weights + ["balanced_subsample"],
            },
            "n_iter": 20,
            "max_train_rows": None,
        },
        "xgboost": {
            "baseline": XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "search_space": {
                "model__n_estimators": randint(200, 1501),
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_depth": randint(2, 11),
                "model__min_child_weight": loguniform(1, 50),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__reg_lambda": loguniform(1e-2, 10),
                # 1.0 = no weighting; 1.42 = non-cancelled / cancelled ratio
                "model__scale_pos_weight": [1.0, 1.42],
            },
            "n_iter": 40,
            "max_train_rows": None,
        },
        "knn": {
            "baseline": KNeighborsClassifier(n_jobs=-1),
            "search_space": {
                "model__n_neighbors": randint(5, 201),
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
            "n_iter": 20,
            "max_train_rows": None,
        },
        "mlp": {
            # early_stopping is a fixed setting for both versions (run time).
            "baseline": MLPClassifier(
                random_state=RANDOM_STATE, early_stopping=True
            ),
            "search_space": {
                "model__hidden_layer_sizes": [
                    (64,), (128,), (64, 32), (128, 64), (256, 128),
                ],
                "model__alpha": loguniform(1e-5, 1e-1),
                "model__learning_rate_init": loguniform(1e-4, 1e-2),
                "model__batch_size": [64, 128, 256],
            },
            "n_iter": 15,
            "max_train_rows": None,
        },
        "svm": {
            "baseline": SVC(
                kernel="rbf", probability=True, random_state=RANDOM_STATE
            ),
            "search_space": {
                "model__C": loguniform(0.1, 100),
                "model__gamma": loguniform(1e-4, 1e-1),
                "model__class_weight": class_weights,
            },
            "n_iter": 15,
            "max_train_rows": SVM_TRAINING_ROWS,
        },
    }


def tuned_estimator(name, tuning_dir=DEFAULT_TUNING_DIR):
    """Unfitted estimator with the best hyperparameters found by tuning."""
    params_file = Path(tuning_dir) / f"{name}_best_params.json"
    if not params_file.exists():
        raise FileNotFoundError(
            f"{params_file} not found - run 'python -m "
            f"src.classification.run_experiments --model {name}' first."
        )
    with open(params_file) as file:
        params = json.load(file)
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    estimator = clone(tunable_models()[name]["baseline"])
    return estimator.set_params(**params)


def search_space_table():
    """One row per (model, hyperparameter) for the report."""
    rows = []
    for name, spec in tunable_models().items():
        for parameter, values in spec["search_space"].items():
            rows.append(
                {
                    "model": name,
                    "hyperparameter": parameter.removeprefix("model__"),
                    "search_values": describe_search_values(values),
                    "n_iter": spec["n_iter"],
                    "training_rows": spec["max_train_rows"] or "all",
                }
            )
    return rows


def main():
    """Print the registry so it can be checked without training anything."""
    print("Reference models:", ", ".join(REFERENCE_MODELS))
    print()
    for name, spec in tunable_models().items():
        rows = spec["max_train_rows"] or "all"
        print(f"{name}: n_iter={spec['n_iter']}, training rows={rows}")
        for parameter, values in spec["search_space"].items():
            short_name = parameter.removeprefix("model__")
            print(f"    {short_name}: {describe_search_values(values)}")
    total = len(REFERENCE_MODELS) + 2 * len(tunable_models())
    print(f"\nTotal configurations: {total}")


if __name__ == "__main__":
    main()
