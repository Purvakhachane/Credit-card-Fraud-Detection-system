# 💳 Credit Card Fraud Detection

> A complete end-to-end machine learning project for detecting fraudulent credit card transactions using Python, scikit-learn, and imbalanced-learn.

---

## 📌 Project Overview

Credit card fraud costs the global economy **billions of dollars annually**. This project tackles fraud detection as a **binary classification problem** on a highly imbalanced dataset of 284,807 European cardholder transactions — where only **0.172%** are fraudulent.

### Key Features

| Feature | Details |
|---|---|
| **Dataset** | 284,807 transactions, 28 PCA features (V1–V28), Amount, Time |
| **Imbalance handling** | SMOTE oversampling + NearMiss undersampling |
| **Classifiers** | Logistic Regression, Random Forest, Decision Tree, SVM, KNN |
| **Validation** | StratifiedKFold (5-fold) cross-validation |
| **Metrics** | Accuracy, Precision, Recall, F1, ROC-AUC, Average Precision |
| **Outputs** | 10 publication-quality plots + CSV report + saved model |

---

## 🗂 Project Structure

```
Credit Card fraud system/
├── data/
│   └── creditcard.csv          ← (download from Kaggle — optional)
├── notebooks/
│   └── fraud_detection.ipynb   ← Jupyter walkthrough
├── src/
│   ├── data_loader.py          ← Dataset loading + synthetic fallback
│   ├── preprocessing.py        ← Scaling, splitting, SMOTE/NearMiss
│   ├── models.py               ← 5 classifiers + cross-validation
│   ├── evaluation.py           ← Metrics, ROC, PR, learning curves
│   └── visualizations.py       ← All plotting utilities
├── outputs/
│   ├── figures/                ← Saved PNG plots
│   ├── models/                 ← Saved best model (joblib)
│   └── report.csv              ← Metrics summary
├── main.py                     ← End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Download the real dataset

Download `creditcard.csv` from Kaggle:
👉 https://www.kaggle.com/mlg-ulb/creditcardfraud

Place it in the `data/` folder:
```
data/creditcard.csv
```

> **Note:** If the CSV is not found, the pipeline automatically generates a **synthetic dataset** with the same statistical properties — so the project runs out of the box!

---

## 🚀 Running the Pipeline

### With synthetic data (no setup needed):
```bash
python main.py
```

### With the real Kaggle dataset:
```bash
python main.py --data data/creditcard.csv
```

### Fast mode (skips SVM/KNN for speed):
```bash
python main.py --fast
```

### Jupyter Notebook:
```bash
python -m notebook notebooks/fraud_detection.ipynb
```

---

## 📊 Output Plots

| File | Description |
|---|---|
| `01_class_distribution.png` | Bar + pie chart of class imbalance |
| `02_correlation_heatmap.png` | Feature correlation matrix |
| `03_amount_distribution.png` | Transaction amount distributions |
| `04_confusion_matrices.png` | Confusion matrices for all classifiers |
| `05_roc_curves.png` | ROC curves with AUC values |
| `06_precision_recall_curves.png` | PR curves (crucial for imbalanced data) |
| `07_cv_score_comparison.png` | Cross-validation metrics comparison |
| `08_learning_curves.png` | Learning curves (train vs CV score) |
| `09_resampling_comparison.png` | Original vs SMOTE vs NearMiss comparison |
| `10_feature_importance.png` | Top 20 features from Random Forest |

### Sample Charts

![Class Distribution](outputs/figures/01_class_distribution.png)

![ROC Curves](outputs/figures/05_roc_curves.png)

![Precision-Recall Curves](outputs/figures/06_precision_recall_curves.png)

---

## 🧠 Machine Learning Pipeline

```
Raw Data
   │
   ├─► EDA (class distribution, correlations, amounts)
   │
   ▼
Feature Scaling (StandardScaler on Amount & Time)
   │
   ▼
Train/Test Split (80/20, stratified)
   │
   ├─► SMOTE  → oversample minority class
   ├─► NearMiss → undersample majority class
   │
   ▼
5-Fold Stratified Cross-Validation
   │
   ├─► Logistic Regression
   ├─► Random Forest
   ├─► Decision Tree
   ├─► SVM (RBF kernel)
   └─► KNN
   │
   ▼
Test Set Evaluation
   │
   ├─► Confusion Matrices
   ├─► ROC Curves + AUC
   ├─► Precision-Recall Curves
   └─► Learning Curves
   │
   ▼
Best Model Saved (joblib)
```

---

## 📈 Why Precision-Recall over ROC?

With extreme class imbalance (0.172% fraud), **ROC-AUC can be misleadingly high** because it accounts for true negatives, which dominate. The **Precision-Recall curve** is a better indicator of model performance on the minority class.

- **High Recall** → catches most frauds (fewer missed frauds)
- **High Precision** → fewer false alarms (fewer legit transactions flagged)
- **F1 Score** → harmonic mean, balances both

---

## 🔑 Key Concepts

### SMOTE (Synthetic Minority Oversampling Technique)
Creates synthetic fraud samples by interpolating between existing fraud instances in feature space. This prevents the model from simply ignoring the minority class.

### NearMiss Undersampling
Reduces legitimate transactions by keeping only those closest to the fraud decision boundary, making the boundary more informative.

### StratifiedKFold CV
Ensures each fold maintains the original class ratio, preventing data leakage and giving reliable performance estimates.

---

## 📦 Dependencies

```
pandas, numpy, scikit-learn, imbalanced-learn,
matplotlib, seaborn, joblib, jupyter
```

---

## 📄 License

MIT License — free for educational and research use.
