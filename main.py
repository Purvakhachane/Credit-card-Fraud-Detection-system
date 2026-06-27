"""
main.py
=======
End-to-end Credit Card Fraud Detection Pipeline

Usage
-----
    # Use synthetic data (default — no Kaggle CSV needed):
    python main.py

    # Use real creditcard.csv:
    python main.py --data data/creditcard.csv

    # Skip slow models (SVM/KNN) for a quick run:
    python main.py --fast

Outputs
-------
    outputs/figures/   — all plots (PNG)
    outputs/models/    — best model saved with joblib
    outputs/report.csv — metrics summary table
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

# ── Local modules ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from src.data_loader    import load_dataset, print_class_distribution
from src.preprocessing  import prepare_features, split_data, get_resampled_datasets
from src.models         import train_all_classifiers, fit_final_models, get_classifiers
from src.evaluation     import (
    compute_confusion_matrices,
    compute_roc_data,
    compute_pr_data,
    compute_learning_curves,
    print_classification_reports,
    build_summary_table,
    identify_best_model,
)
from src.visualizations import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_amount_distribution,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_precision_recall_curves,
    plot_cv_scores,
    plot_learning_curves,
    plot_resampling_comparison,
    plot_feature_importance,
)

# ── Output directories ─────────────────────────────────────────────────────
OUTPUT_FIGURES = os.path.join("outputs", "figures")
OUTPUT_MODELS  = os.path.join("outputs", "models")
os.makedirs(OUTPUT_FIGURES, exist_ok=True)
os.makedirs(OUTPUT_MODELS,  exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(data_path: str = None, fast_mode: bool = True):
    t_start = time.time()
    _banner("CREDIT CARD FRAUD DETECTION PIPELINE")

    # ── 1. Load Data ──────────────────────────────────────────────────────
    _section("1. Loading Dataset")
    df = load_dataset(filepath=data_path, use_synthetic=(data_path is None))
    print_class_distribution(df)

    # ── 2. EDA Plots ─────────────────────────────────────────────────────
    _section("2. Exploratory Data Analysis")
    plot_class_distribution(df["Class"].values, OUTPUT_FIGURES)
    plot_amount_distribution(df, OUTPUT_FIGURES)
    plot_correlation_heatmap(df, OUTPUT_FIGURES)

    # ── 3. Preprocessing ─────────────────────────────────────────────────
    _section("3. Preprocessing & Feature Scaling")
    X, y, feature_names = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # ── 4. Resampling ─────────────────────────────────────────────────────
    _section("4. Resampling Strategies")
    resampled_datasets = get_resampled_datasets(X_train, y_train)

    # -- 5. Cross-Validation (on SMOTE-balanced data) ---------------------
    _section("5. Cross-Validation (SMOTE-balanced training data)")
    X_smote, y_smote = resampled_datasets["smote"]

    if fast_mode:
        print("[Pipeline] Fast mode: skipping SVM and KNN for speed.")

    cv_results = train_all_classifiers(
        X_smote,
        y_smote,
        n_splits=2 if fast_mode else 3,
        include_slow_models=not fast_mode,
    )
    plot_cv_scores(cv_results, OUTPUT_FIGURES)

    # -- 6. Resampling Comparison (quick score only, no full CV) -----------
    _section("6. Resampling Strategy Comparison")
    resampling_cv_results = {}
    for strategy, (X_res, y_res) in resampled_datasets.items():
        print(f"\n  Strategy: {strategy.upper()}")
        resampling_cv_results[strategy] = train_all_classifiers(
            X_res,
            y_res,
            n_splits=2 if fast_mode else 3,
            include_slow_models=not fast_mode,
        )
    plot_resampling_comparison(resampling_cv_results, OUTPUT_FIGURES)

    # ── 7. Final Model Training (on SMOTE data) ───────────────────────────
    _section("7. Final Model Training (Full Train Set — SMOTE)")
    fitted_models = fit_final_models(
        X_smote,
        y_smote,
        include_slow_models=not fast_mode,
    )

    # ── 8. Evaluation on Hold-Out Test Set ───────────────────────────────
    _section("8. Test Set Evaluation")
    cms      = compute_confusion_matrices(fitted_models, X_test, y_test)
    roc_data = compute_roc_data(fitted_models, X_test, y_test)
    pr_data  = compute_pr_data(fitted_models, X_test, y_test)

    print_classification_reports(fitted_models, X_test, y_test)
    plot_confusion_matrices(cms, OUTPUT_FIGURES)
    plot_roc_curves(roc_data, OUTPUT_FIGURES)
    plot_precision_recall_curves(pr_data, OUTPUT_FIGURES)

    # ── 9. Learning Curves (top 2 models) ────────────────────────────────
    _section("9. Learning Curves")
    lc_data = compute_learning_curves(fitted_models, X_smote, y_smote, top_n=2)
    plot_learning_curves(lc_data, OUTPUT_FIGURES)

    # ── 10. Feature Importance (Random Forest) ───────────────────────────
    _section("10. Feature Importance")
    rf_clf = fitted_models.get("Random Forest")
    if rf_clf is not None:
        plot_feature_importance(rf_clf.feature_importances_, feature_names, OUTPUT_FIGURES)

    # ── 11. Summary Report ────────────────────────────────────────────────
    _section("11. Summary Report")
    summary_df = build_summary_table(fitted_models, roc_data, pr_data, X_test, y_test)
    best_model_name = identify_best_model(summary_df)

    print("\n" + "=" * 60)
    print("  MODEL PERFORMANCE SUMMARY (sorted by F1)")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print(f"\n  [BEST] Best Model: {best_model_name}")
    print("=" * 60)

    # Save CSV report
    report_path = os.path.join("outputs", "report.csv")
    summary_df.to_csv(report_path, index=False)
    print(f"\n  [Saved] {report_path}")

    # -- 12. Save Best Model -----------------------------------------------
    _section("12. Saving Best Model")
    best_clf  = fitted_models[best_model_name]
    model_path = os.path.join(OUTPUT_MODELS, "best_model.joblib")
    joblib.dump(best_clf, model_path)
    print(f"  [OK] Saved '{best_model_name}' -> {model_path}")

    # -- Done --------------------------------------------------------------
    elapsed = time.time() - t_start
    _banner(f"PIPELINE COMPLETE  ({elapsed:.1f}s)")
    print(f"  Figures saved to : {os.path.abspath(OUTPUT_FIGURES)}")
    print(f"  Report saved to  : {os.path.abspath(report_path)}")
    print(f"  Best model saved : {os.path.abspath(model_path)}\n")

    return summary_df, fitted_models


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _banner(text: str):
    line = "=" * 60
    print(f"\n{line}")
    print(f"  {text}")
    print(f"{line}\n")


def _section(text: str):
    print(f"\n{'-'*60}")
    print(f"  STEP {text}")
    print(f"{'-'*60}")


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection — ML Pipeline"
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to creditcard.csv. If omitted, synthetic data is used."
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Skip slow models (SVM, KNN) for a quick run."
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Run the full model suite including SVM and KNN (slower)."
    )
    args = parser.parse_args()

    fast_mode = args.fast or not args.full
    run_pipeline(data_path=args.data, fast_mode=fast_mode)
