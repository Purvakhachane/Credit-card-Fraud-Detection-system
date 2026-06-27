"""
evaluation.py
=============
Model evaluation utilities:
  - Confusion matrix computation
  - ROC curve data
  - Precision-Recall curve data
  - Learning curve data
  - Final metrics report
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
    classification_report,
)
from sklearn.model_selection import learning_curve, StratifiedKFold


# ─────────────────────────────────────────────
#  Per-Model Evaluation
# ─────────────────────────────────────────────

def compute_confusion_matrices(fitted_models: dict,
                                X_test: np.ndarray,
                                y_test: np.ndarray) -> dict:
    """Return {model_name: confusion_matrix} for all fitted models."""
    cms = {}
    for name, clf in fitted_models.items():
        y_pred = clf.predict(X_test)
        cms[name] = confusion_matrix(y_test, y_pred)
    return cms


def compute_roc_data(fitted_models: dict,
                     X_test: np.ndarray,
                     y_test: np.ndarray) -> dict:
    """
    Compute ROC curve data for all models.

    Returns
    -------
    {model_name: (fpr, tpr, auc_value)}
    """
    roc_data = {}
    for name, clf in fitted_models.items():
        if hasattr(clf, "predict_proba"):
            y_scores = clf.predict_proba(X_test)[:, 1]
        else:
            y_scores = clf.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_scores)
        auc_val = auc(fpr, tpr)
        roc_data[name] = (fpr, tpr, auc_val)
    return roc_data


def compute_pr_data(fitted_models: dict,
                    X_test: np.ndarray,
                    y_test: np.ndarray) -> dict:
    """
    Compute Precision-Recall curve data for all models.

    Returns
    -------
    {model_name: (precision, recall, average_precision)}
    """
    pr_data = {}
    for name, clf in fitted_models.items():
        if hasattr(clf, "predict_proba"):
            y_scores = clf.predict_proba(X_test)[:, 1]
        else:
            y_scores = clf.decision_function(X_test)
        precision, recall, _ = precision_recall_curve(y_test, y_scores)
        ap = average_precision_score(y_test, y_scores)
        # reverse so recall is increasing for plotting
        pr_data[name] = (precision[::-1], recall[::-1], ap)
    return pr_data


def compute_learning_curves(fitted_models: dict,
                             X_train: np.ndarray,
                             y_train: np.ndarray,
                             top_n: int = 2) -> dict:
    """
    Compute learning curves for the top N models (by name order).
    Uses F1 scoring with StratifiedKFold CV.

    Returns
    -------
    {model_name: (train_sizes, train_scores, val_scores)}
    """
    lc_data = {}
    selected = dict(list(fitted_models.items())[:top_n])

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    train_sizes = np.linspace(0.1, 1.0, 8)

    for name, clf in selected.items():
        print(f"  [Learning Curve] {name} ...")
        sizes, train_sc, val_sc = learning_curve(
            clf, X_train, y_train,
            train_sizes=train_sizes,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )
        lc_data[name] = (sizes, train_sc, val_sc)

    return lc_data


# ─────────────────────────────────────────────
#  Summary Report
# ─────────────────────────────────────────────

def print_classification_reports(fitted_models: dict,
                                  X_test: np.ndarray,
                                  y_test: np.ndarray) -> None:
    """Print sklearn classification_report for each model."""
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORTS (Test Set)")
    print("=" * 60)
    for name, clf in fitted_models.items():
        y_pred = clf.predict(X_test)
        print(f"\n── {name}")
        print(classification_report(y_test, y_pred,
                                    target_names=["Legitimate", "Fraudulent"]))


def build_summary_table(fitted_models: dict,
                         roc_data: dict,
                         pr_data: dict,
                         X_test: np.ndarray,
                         y_test: np.ndarray) -> pd.DataFrame:
    """
    Build a concise summary DataFrame comparing all models.

    Returns
    -------
    pd.DataFrame with columns: Model, Accuracy, Precision, Recall, F1, ROC-AUC, Avg-Precision
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    rows = []
    for name, clf in fitted_models.items():
        y_pred = clf.predict(X_test)
        _, _, auc_val  = roc_data[name]
        _, _, ap       = pr_data[name]
        rows.append({
            "Model":         name,
            "Accuracy":      round(accuracy_score(y_test, y_pred),   4),
            "Precision":     round(precision_score(y_test, y_pred),  4),
            "Recall":        round(recall_score(y_test, y_pred),     4),
            "F1":            round(f1_score(y_test, y_pred),         4),
            "ROC-AUC":       round(auc_val,                           4),
            "Avg-Precision": round(ap,                                4),
        })

    df = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    return df


def identify_best_model(summary_df: pd.DataFrame) -> str:
    """Return the model name with the highest F1 score."""
    best = summary_df.iloc[0]["Model"]
    return best
