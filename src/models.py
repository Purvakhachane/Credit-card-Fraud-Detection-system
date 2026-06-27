"""
models.py
=========
Defines five classifiers used for credit card fraud detection
and provides cross-validation training utilities.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────
#  Classifier Definitions
# ─────────────────────────────────────────────

def get_classifiers(include_slow_models: bool = True) -> dict:
    """
    Return a dict of {name: sklearn estimator} for all 5 classifiers.
    Each is tuned for imbalanced fraud detection.
    """
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        ),
        "SVM": CalibratedClassifierCV(
            LinearSVC(
                class_weight="balanced",
                max_iter=2000,
                random_state=42,
            ),
            cv=3,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1,
        ),
    }
    if not include_slow_models:
        classifiers.pop("SVM", None)
        classifiers.pop("KNN", None)

    return classifiers


# ─────────────────────────────────────────────
#  Cross-Validation Training
# ─────────────────────────────────────────────

SCORING = {
    "accuracy":  "accuracy",
    "precision": "precision",
    "recall":    "recall",
    "f1":        "f1",
    "roc_auc":   "roc_auc",
}


def cross_validate_classifier(name: str, clf, X: np.ndarray, y: np.ndarray,
                               n_splits: int = 5) -> dict:
    """
    Run StratifiedKFold cross-validation for a single classifier.

    Parameters
    ----------
    name     : display name
    clf      : sklearn estimator
    X, y     : feature matrix and target
    n_splits : number of CV folds (default 5)

    Returns
    -------
    dict with mean ± std for each metric
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_results = cross_validate(clf, X, y, cv=cv, scoring=SCORING,
                                return_train_score=False, n_jobs=-1)

    summary = {}
    print(f"\n  +-- {name}")
    for metric in SCORING:
        key = f"test_{metric}"
        mean_val = cv_results[key].mean()
        std_val  = cv_results[key].std()
        summary[metric] = {"mean": mean_val, "std": std_val, "scores": cv_results[key]}
        print(f"  |  {metric:<12}: {mean_val:.4f} +/- {std_val:.4f}")
    print(f"  +{'--'*20}")
    return summary


def train_all_classifiers(X: np.ndarray, y: np.ndarray,
                           n_splits: int = 5,
                           include_slow_models: bool = True) -> dict:
    """
    Cross-validate all 5 classifiers and return aggregated results.

    Returns
    -------
    {
        "Logistic Regression": { "accuracy": {...}, "f1": {...}, ... },
        "Random Forest":       { ... },
        ...
    }
    """
    classifiers = get_classifiers(include_slow_models=include_slow_models)
    all_results = {}

    print("\n" + "=" * 55)
    print(f"  CROSS-VALIDATION ({n_splits}-FOLD STRATIFIED K-FOLD)")
    print("=" * 55)

    for name, clf in classifiers.items():
        all_results[name] = cross_validate_classifier(name, clf, X, y, n_splits)

    return all_results


def fit_final_models(X_train: np.ndarray, y_train: np.ndarray,
                     include_slow_models: bool = True) -> dict:
    """
    Fit all classifiers on the full training set (after CV selection).
    Returns dict of fitted estimators for evaluation on the test set.
    """
    classifiers = get_classifiers(include_slow_models=include_slow_models)
    fitted = {}
    print("\n[Models] Fitting final models on full training set...")

    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        fitted[name] = clf
        print(f"  [OK] {name} fitted")

    return fitted
