"""
visualizations.py
=================
All plotting utilities for the fraud detection project.
Uses a dark, polished Seaborn/Matplotlib theme.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────────
#  Global Theme
# ─────────────────────────────────────────────

FRAUD_COLOR  = "#FF4C6A"
LEGIT_COLOR  = "#4CC9F0"
PALETTE      = [LEGIT_COLOR, FRAUD_COLOR]
BG_COLOR     = "#0F1117"
SURFACE_COLOR = "#1A1D2E"
TEXT_COLOR   = "#E8EAF6"
GRID_COLOR   = "#2A2D3E"
ACCENT_COLORS = ["#4CC9F0", "#FF4C6A", "#7B2D8B", "#F7B731", "#26de81",
                 "#45AAF2", "#FC5C65", "#A55EEA", "#FED330", "#2BCB94"]

def _apply_dark_theme():
    plt.rcParams.update({
        "figure.facecolor":  BG_COLOR,
        "axes.facecolor":    SURFACE_COLOR,
        "axes.edgecolor":    GRID_COLOR,
        "axes.labelcolor":   TEXT_COLOR,
        "axes.titlecolor":   TEXT_COLOR,
        "xtick.color":       TEXT_COLOR,
        "ytick.color":       TEXT_COLOR,
        "text.color":        TEXT_COLOR,
        "grid.color":        GRID_COLOR,
        "grid.linewidth":    0.5,
        "legend.facecolor":  SURFACE_COLOR,
        "legend.edgecolor":  GRID_COLOR,
        "font.family":       "DejaVu Sans",
        "font.size":         11,
        "axes.titlesize":    14,
        "axes.labelsize":    12,
    })

_apply_dark_theme()


def _save(fig, output_dir: str, filename: str):
    """Save figure to output directory."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [Saved] {path}")
    return path


# ─────────────────────────────────────────────
#  Plot 1 — Class Distribution
# ─────────────────────────────────────────────

def plot_class_distribution(y, output_dir: str):
    """Bar chart of class imbalance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Credit Card Fraud — Class Distribution", fontsize=16, fontweight="bold",
                 color=TEXT_COLOR, y=1.02)

    labels = ["Legitimate (0)", "Fraudulent (1)"]
    counts = [np.sum(y == 0), np.sum(y == 1)]
    colors = PALETTE

    # Bar chart
    bars = axes[0].bar(labels, counts, color=colors, width=0.5, edgecolor=GRID_COLOR,
                       linewidth=1.5)
    axes[0].set_title("Transaction Count by Class")
    axes[0].set_ylabel("Number of Transactions")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    axes[0].grid(axis="y", alpha=0.3)
    for bar, count in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                     f"{count:,}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=11)

    # Pie chart
    wedges, texts, autotexts = axes[1].pie(
        counts, labels=labels, colors=colors, autopct="%1.3f%%",
        startangle=140, pctdistance=0.75,
        wedgeprops={"edgecolor": BG_COLOR, "linewidth": 2}
    )
    for at in autotexts:
        at.set_color(TEXT_COLOR)
        at.set_fontsize(10)
    axes[1].set_title("Class Proportion")
    axes[1].set_facecolor(SURFACE_COLOR)

    fig.tight_layout()
    return _save(fig, output_dir, "01_class_distribution.png")


# ─────────────────────────────────────────────
#  Plot 2 — Feature Correlation Heatmap
# ─────────────────────────────────────────────

def plot_correlation_heatmap(df, output_dir: str):
    """Correlation heatmap of all numeric features."""
    fig, ax = plt.subplots(figsize=(18, 14))
    fig.suptitle("Feature Correlation Matrix", fontsize=16, fontweight="bold", color=TEXT_COLOR)

    # Use a sample if dataset is huge
    sample = df.sample(min(10_000, len(df)), random_state=42)
    corr = sample.drop(columns=["Class"], errors="ignore").corr()

    cmap = LinearSegmentedColormap.from_list(
        "fraud_cmap", ["#4CC9F0", SURFACE_COLOR, "#FF4C6A"]
    )
    sns.heatmap(
        corr, ax=ax, cmap=cmap, center=0,
        linewidths=0.3, linecolor=BG_COLOR,
        annot=False, square=True,
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
    )
    ax.set_title("All Features (V1–V28, Amount, Time)", pad=12)
    fig.tight_layout()
    return _save(fig, output_dir, "02_correlation_heatmap.png")


# ─────────────────────────────────────────────
#  Plot 3 — Amount Distribution
# ─────────────────────────────────────────────

def plot_amount_distribution(df, output_dir: str):
    """Transaction amount distributions for fraud vs legit."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Transaction Amount Distribution", fontsize=16, fontweight="bold", color=TEXT_COLOR)

    legit = df[df["Class"] == 0]["Amount"]
    fraud = df[df["Class"] == 1]["Amount"]

    # Histogram
    axes[0].hist(legit.clip(upper=legit.quantile(0.99)), bins=60,
                 color=LEGIT_COLOR, alpha=0.7, label="Legitimate", density=True)
    axes[0].hist(fraud.clip(upper=fraud.quantile(0.99)), bins=60,
                 color=FRAUD_COLOR, alpha=0.7, label="Fraudulent", density=True)
    axes[0].set_title("Amount Histogram (clipped 99th pct)")
    axes[0].set_xlabel("Amount ($)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Box plot
    data   = [legit.values, fraud.values]
    bp = axes[1].boxplot(data, patch_artist=True, notch=True,
                         medianprops={"color": "white", "linewidth": 2},
                         whiskerprops={"color": TEXT_COLOR},
                         capprops={"color": TEXT_COLOR},
                         flierprops={"markerfacecolor": GRID_COLOR, "markersize": 2})
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Legitimate", "Fraudulent"])
    axes[1].set_title("Amount Box Plot")
    axes[1].set_ylabel("Amount ($)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return _save(fig, output_dir, "03_amount_distribution.png")


# ─────────────────────────────────────────────
#  Plot 4 — Confusion Matrices
# ─────────────────────────────────────────────

def plot_confusion_matrices(cms: dict, output_dir: str):
    """Grid of confusion matrices for all classifiers."""
    n = len(cms)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    fig.suptitle("Confusion Matrices — All Classifiers", fontsize=16,
                 fontweight="bold", color=TEXT_COLOR, y=1.01)

    axes_flat = np.array(axes).flatten() if n > 1 else [axes]
    cmap = LinearSegmentedColormap.from_list("cm_cmap", [SURFACE_COLOR, LEGIT_COLOR])

    for ax, (name, cm) in zip(axes_flat, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                    linewidths=1, linecolor=BG_COLOR,
                    cbar_kws={"shrink": 0.7},
                    annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticklabels(["Legit", "Fraud"])
        ax.set_yticklabels(["Legit", "Fraud"], rotation=0)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.tight_layout()
    return _save(fig, output_dir, "04_confusion_matrices.png")


# ─────────────────────────────────────────────
#  Plot 5 — ROC Curves
# ─────────────────────────────────────────────

def plot_roc_curves(roc_data: dict, output_dir: str):
    """Overlay ROC curves for all classifiers."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor(SURFACE_COLOR)

    ax.plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4, label="Random Classifier (AUC=0.50)")

    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), ACCENT_COLORS):
        ax.plot(fpr, tpr, lw=2.5, color=color,
                label=f"{name}  (AUC = {auc_val:.4f})")

    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="white")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Classifiers", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    fig.tight_layout()
    return _save(fig, output_dir, "05_roc_curves.png")


# ─────────────────────────────────────────────
#  Plot 6 — Precision-Recall Curves
# ─────────────────────────────────────────────

def plot_precision_recall_curves(pr_data: dict, output_dir: str):
    """Overlay PR curves (more informative than ROC for imbalanced data)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor(SURFACE_COLOR)

    for (name, (precision, recall, ap)), color in zip(pr_data.items(), ACCENT_COLORS):
        ax.plot(recall, precision, lw=2.5, color=color,
                label=f"{name}  (AP = {ap:.4f})")
        ax.fill_between(recall, precision, alpha=0.05, color=color)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — All Classifiers", fontsize=15, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    fig.tight_layout()
    return _save(fig, output_dir, "06_precision_recall_curves.png")


# ─────────────────────────────────────────────
#  Plot 7 — CV Score Comparison
# ─────────────────────────────────────────────

def plot_cv_scores(cv_results: dict, output_dir: str):
    """Grouped bar chart comparing CV metrics across classifiers."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    names = list(cv_results.keys())
    n_metrics = len(metrics)
    n_models  = len(names)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(n_metrics)
    width = 0.8 / n_models

    for i, (name, results) in enumerate(cv_results.items()):
        means = [results[m]["mean"] for m in metrics]
        stds  = [results[m]["std"]  for m in metrics]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width * 0.9, label=name,
                      color=ACCENT_COLORS[i % len(ACCENT_COLORS)],
                      alpha=0.85, edgecolor=BG_COLOR, linewidth=0.8)
        ax.errorbar(x + offset, means, yerr=stds, fmt="none",
                    ecolor="white", elinewidth=1, capsize=3, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Validation Metric Comparison — All Classifiers",
                 fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}"))

    fig.tight_layout()
    return _save(fig, output_dir, "07_cv_score_comparison.png")


# ─────────────────────────────────────────────
#  Plot 8 — Learning Curves
# ─────────────────────────────────────────────

def plot_learning_curves(lc_data: dict, output_dir: str):
    """Learning curves showing train vs validation score across training sizes."""
    n = len(lc_data)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 6))
    if n == 1:
        axes = [axes]
    fig.suptitle("Learning Curves", fontsize=16, fontweight="bold", color=TEXT_COLOR)

    for ax, (name, (train_sizes, train_scores, val_scores)) in zip(axes, lc_data.items()):
        train_mean = train_scores.mean(axis=1)
        train_std  = train_scores.std(axis=1)
        val_mean   = val_scores.mean(axis=1)
        val_std    = val_scores.std(axis=1)

        ax.plot(train_sizes, train_mean, "o-", color=LEGIT_COLOR, lw=2.5, label="Training Score")
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.15, color=LEGIT_COLOR)

        ax.plot(train_sizes, val_mean, "s-", color=FRAUD_COLOR, lw=2.5, label="CV Score")
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.15, color=FRAUD_COLOR)

        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Training Set Size")
        ax.set_ylabel("F1 Score")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1.05)

    fig.tight_layout()
    return _save(fig, output_dir, "08_learning_curves.png")


# ─────────────────────────────────────────────
#  Plot 9 — Resampling Comparison
# ─────────────────────────────────────────────

def plot_resampling_comparison(resampling_results: dict, output_dir: str):
    """Bar chart comparing model F1/ROC-AUC across resampling strategies."""
    strategies = list(resampling_results.keys())
    models     = list(next(iter(resampling_results.values())).keys())

    metrics_to_plot = ["f1", "roc_auc"]
    metric_labels   = ["F1 Score", "ROC-AUC"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Resampling Strategy Comparison", fontsize=16, fontweight="bold", color=TEXT_COLOR)

    strategy_colors = {
        "original":  "#45AAF2",
        "smote":     "#26de81",
        "nearmiss":  "#FC5C65",
    }

    for ax, metric, mlabel in zip(axes, metrics_to_plot, metric_labels):
        x      = np.arange(len(models))
        width  = 0.25
        n_strat = len(strategies)

        for i, strat in enumerate(strategies):
            values = [resampling_results[strat][m][metric]["mean"] for m in models]
            offset = (i - n_strat / 2 + 0.5) * width
            ax.bar(x + offset, values, width * 0.9,
                   label=strat.capitalize(),
                   color=strategy_colors.get(strat, ACCENT_COLORS[i]),
                   alpha=0.85, edgecolor=BG_COLOR)

        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(mlabel)
        ax.set_title(f"{mlabel} by Strategy")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return _save(fig, output_dir, "09_resampling_comparison.png")


# ─────────────────────────────────────────────
#  Plot 10 — Feature Importance (Random Forest)
# ─────────────────────────────────────────────

def plot_feature_importance(importances: np.ndarray, feature_names: list,
                             output_dir: str, top_n: int = 20):
    """Horizontal bar chart of top N feature importances from Random Forest."""
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_vals     = importances[indices]

    # Color gradient by importance
    norm_vals = (top_vals - top_vals.min()) / (top_vals.max() - top_vals.min() + 1e-9)
    colors = plt.cm.plasma(norm_vals)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top_features)), top_vals[::-1], color=colors[::-1],
            edgecolor=BG_COLOR, linewidth=0.5)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title(f"Top {top_n} Feature Importances — Random Forest",
                 fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, top_vals.max() * 1.15)

    # Add value labels
    for i, val in enumerate(top_vals[::-1]):
        ax.text(val + top_vals.max() * 0.01, i, f"{val:.4f}",
                va="center", color=TEXT_COLOR, fontsize=9)

    fig.tight_layout()
    return _save(fig, output_dir, "10_feature_importance.png")
