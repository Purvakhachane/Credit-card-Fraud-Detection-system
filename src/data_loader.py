"""
data_loader.py
==============
Handles loading the credit card fraud dataset.
Supports both real Kaggle CSV and synthetic data generation for testing.
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
EXPECTED_COLUMNS = ["Time", "Amount", "Class"]
DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")


# ─────────────────────────────────────────────
#  Loaders
# ─────────────────────────────────────────────

def load_dataset(filepath: str = None, use_synthetic: bool = False) -> pd.DataFrame:
    """
    Load the credit card fraud dataset.

    Parameters
    ----------
    filepath : str, optional
        Path to creditcard.csv. Falls back to default data/ location.
    use_synthetic : bool
        If True (or CSV not found), generate a synthetic dataset.

    Returns
    -------
    pd.DataFrame
        DataFrame with features (V1–V28, Amount, Time) and target (Class).
    """
    if not use_synthetic:
        path = filepath or DEFAULT_DATA_PATH
        if os.path.isfile(path):
            print(f"[DataLoader] Loading real dataset from: {path}")
            df = pd.read_csv(path)
            _validate_dataframe(df)
            return df
        else:
            print("[DataLoader] WARNING: creditcard.csv not found -- falling back to synthetic data.")
            print(f"[DataLoader]    Expected path: {os.path.abspath(path)}")
            print("[DataLoader]    Download it from: https://www.kaggle.com/mlg-ulb/creditcardfraud")

    return _generate_synthetic_data()


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Basic sanity checks on the loaded DataFrame."""
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"[DataLoader] Missing expected column: '{col}'")
    if df.isnull().sum().sum() > 0:
        print(f"[DataLoader] WARNING: Dataset contains {df.isnull().sum().sum()} null values -- dropping rows.")
        df.dropna(inplace=True)


def _generate_synthetic_data(n_samples: int = 10_000, fraud_ratio: float = 0.00172,
                              random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mimics creditcard.csv statistics.

    - 28 PCA features (V1–V28), Time, Amount, Class
    - Class imbalance matches real dataset (~0.172% fraud)
    """
    print(f"[DataLoader] Generating synthetic dataset with {n_samples:,} samples "
          f"({fraud_ratio*100:.3f}% fraud)...")

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=20,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[1 - fraud_ratio, fraud_ratio],
        flip_y=0,
        random_state=random_state,
    )

    rng = np.random.default_rng(random_state)

    # Build feature columns V1–V28
    v_cols = {f"V{i}": X[:, i - 1] for i in range(1, 29)}

    # Simulate Time (seconds elapsed over 2 days)
    time_vals = np.sort(rng.uniform(0, 172_800, n_samples))

    # Simulate Amount — fraud tends to be smaller
    amount_legit = rng.exponential(scale=88, size=n_legit)
    amount_fraud = rng.exponential(scale=122, size=n_fraud)
    amounts = np.empty(n_samples)
    amounts[y == 0] = np.clip(amount_legit, 0, 25_000)
    amounts[y == 1] = np.clip(amount_fraud, 0, 2_500)

    df = pd.DataFrame({"Time": time_vals, **v_cols, "Amount": amounts, "Class": y})

    print(f"[DataLoader] Synthetic data ready -- "
          f"Legit: {(y==0).sum():,} | Fraud: {(y==1).sum():,}")
    return df


# ─────────────────────────────────────────────
#  Utility
# ─────────────────────────────────────────────

def print_class_distribution(df: pd.DataFrame) -> None:
    """Display class balance statistics."""
    counts = df["Class"].value_counts()
    total = len(df)
    fraud_pct = counts.get(1, 0) / total * 100
    legit_pct = counts.get(0, 0) / total * 100

    print("\n" + "=" * 50)
    print("  CLASS DISTRIBUTION")
    print("=" * 50)
    print(f"  Total transactions : {total:>10,}")
    print(f"  Legitimate (0)     : {counts.get(0, 0):>10,}  ({legit_pct:.3f}%)")
    print(f"  Fraudulent (1)     : {counts.get(1, 0):>10,}  ({fraud_pct:.3f}%)")
    print(f"  Imbalance ratio    : {counts.get(0,0)/max(counts.get(1,1), 1):.1f}:1")
    print("=" * 50 + "\n")
