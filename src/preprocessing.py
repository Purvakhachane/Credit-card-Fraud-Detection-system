"""
preprocessing.py
================
Feature scaling, train/test splitting, and class-imbalance resampling
using SMOTE (oversampling) and NearMiss (undersampling).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss


# ─────────────────────────────────────────────
#  Feature Engineering & Splitting
# ─────────────────────────────────────────────

def prepare_features(df: pd.DataFrame):
    """
    Scale 'Amount' and 'Time', drop originals, return X and y arrays.

    Returns
    -------
    X : np.ndarray  — feature matrix
    y : np.ndarray  — binary target (0 = legit, 1 = fraud)
    feature_names : list[str]
    """
    df = df.copy()

    scaler = StandardScaler()
    df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
    df["scaled_time"] = scaler.fit_transform(df[["Time"]])
    df.drop(["Amount", "Time"], axis=1, inplace=True)

    # Move scaled columns to front for clarity
    cols = ["scaled_time", "scaled_amount"] + [
        c for c in df.columns if c not in ("scaled_time", "scaled_amount", "Class")
    ]
    X = df[cols].values
    y = df["Class"].values
    feature_names = cols

    print(f"[Preprocessing] Feature matrix shape: {X.shape}")
    print(f"[Preprocessing] Target distribution  — 0: {(y==0).sum():,} | 1: {(y==1).sum():,}")
    return X, y, feature_names


def split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
               random_state: int = 42):
    """
    Stratified train/test split preserving class proportions.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    print(f"[Preprocessing] Train size: {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
#  Resampling Strategies
# ─────────────────────────────────────────────

def apply_smote(X_train: np.ndarray, y_train: np.ndarray,
                random_state: int = 42):
    """
    SMOTE Oversampling — synthesise minority (fraud) samples until balanced.

    Returns
    -------
    X_res, y_res : resampled arrays
    """
    print("\n[Preprocessing] Applying SMOTE oversampling...")
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)

    unique, counts = np.unique(y_res, return_counts=True)
    for cls, cnt in zip(unique, counts):
        label = "Fraud" if cls == 1 else "Legit"
        print(f"  {label} ({cls}): {cnt:,}")
    return X_res, y_res


def apply_nearmiss(X_train: np.ndarray, y_train: np.ndarray, version: int = 1,
                   max_majority: int = 20_000, random_state: int = 42):
    """
    NearMiss Undersampling — reduce majority (legit) samples.

    Parameters
    ----------
    version : int
        NearMiss version (1, 2, or 3). Default=1.
    max_majority : int
        Cap majority class at this many samples before running NearMiss
        to avoid O(n^2) KNN on hundreds of thousands of rows.

    Returns
    -------
    X_res, y_res : resampled arrays
    """
    print(f"\n[Preprocessing] Applying NearMiss-{version} undersampling...")

    # Subsample majority class first to keep NearMiss tractable
    rng = np.random.default_rng(random_state)
    minority_mask = y_train == 1
    majority_mask = y_train == 0
    n_minority = minority_mask.sum()
    n_majority = majority_mask.sum()

    if n_majority > max_majority:
        print(f"  Subsampling majority from {n_majority:,} -> {max_majority:,} before NearMiss...")
        maj_idx = np.where(majority_mask)[0]
        chosen  = rng.choice(maj_idx, size=max_majority, replace=False)
        keep    = np.concatenate([np.where(minority_mask)[0], chosen])
        X_sub   = X_train[keep]
        y_sub   = y_train[keep]
    else:
        X_sub, y_sub = X_train, y_train

    nm = NearMiss(version=version)
    X_res, y_res = nm.fit_resample(X_sub, y_sub)

    unique, counts = np.unique(y_res, return_counts=True)
    for cls, cnt in zip(unique, counts):
        label = "Fraud" if cls == 1 else "Legit"
        print(f"  {label} ({cls}): {cnt:,}")
    return X_res, y_res


def get_resampled_datasets(X_train: np.ndarray, y_train: np.ndarray,
                            random_state: int = 42) -> dict:
    """
    Convenience wrapper returning all resampling strategies as a dict.

    Returns
    -------
    {
        "original":  (X_train, y_train),
        "smote":     (X_smote, y_smote),
        "nearmiss":  (X_nm, y_nm),
    }
    """
    datasets = {"original": (X_train, y_train)}

    X_smote, y_smote = apply_smote(X_train, y_train, random_state=random_state)
    datasets["smote"] = (X_smote, y_smote)

    X_nm, y_nm = apply_nearmiss(X_train, y_train)
    datasets["nearmiss"] = (X_nm, y_nm)

    return datasets
