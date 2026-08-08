"""
src/privacy/distance_metrics.py
--------------------------------
Nearest Neighbor Distance & Memorization Metrics.

Computes:
1. Distance to Closest Record (DCR): Minimum Euclidean distance from synthetic samples to real training records.
2. Nearest Neighbor Distance Ratio (NNDR): d_1 / d_2 ratio.
3. Exact duplicate and near-duplicate (DCR < epsilon) counts.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


def get_normalized_matrix(real_tr_df: pd.DataFrame, target_df: pd.DataFrame, num_cols: list, cat_cols: list):
    """Encodes and scales data into [0, 1] space for distance calculations."""
    prep = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
        ]
    )
    X_ref = prep.fit_transform(real_tr_df)
    X_target = prep.transform(target_df)
    return X_ref, X_target


def compute_dcr_nndr(X_ref: np.ndarray, X_target: np.ndarray):
    """
    Computes DCR (d1) and NNDR (d1 / d2) from X_target to X_ref.
    """
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1)
    nn.fit(X_ref)
    distances, _ = nn.kneighbors(X_target)
    
    d1 = distances[:, 0]
    d2 = distances[:, 1]
    
    # Avoid division by zero
    nndr = d1 / np.maximum(d2, 1e-8)
    
    return d1, nndr


def evaluate_distance_memorization(real_train_df: pd.DataFrame, real_test_df: pd.DataFrame,
                                     syn_df: pd.DataFrame, num_cols: list, cat_cols: list,
                                     near_dup_thresh: float = 0.01) -> dict:
    """
    Evaluates DCR, NNDR, exact duplicates, and near duplicates for a synthetic dataset.
    """
    # 1. Distance to Real Training Data
    X_train_norm, X_syn_norm = get_normalized_matrix(real_train_df, syn_df, num_cols, cat_cols)
    dcr_train, nndr_train = compute_dcr_nndr(X_train_norm, X_syn_norm)
    
    # 2. Distance to Real Test Data (Baseline)
    _, X_test_norm = get_normalized_matrix(real_train_df, real_test_df, num_cols, cat_cols)
    dcr_test, nndr_test = compute_dcr_nndr(X_train_norm, X_test_norm)
    
    # 3. Exact Duplicates
    syn_set = set(tuple(x) for x in syn_df.values)
    train_set = set(tuple(x) for x in real_train_df.values)
    exact_duplicates = len(syn_set.intersection(train_set))
    
    # 4. Near-Duplicates (DCR < epsilon)
    near_duplicates = int(np.sum(dcr_train < near_dup_thresh))
    
    return {
        "dcr_5th_percentile": round(float(np.percentile(dcr_train, 5)), 4),
        "dcr_median": round(float(np.median(dcr_train)), 4),
        "dcr_mean": round(float(np.mean(dcr_train)), 4),
        "nndr_median": round(float(np.median(nndr_train)), 4),
        "dcr_test_baseline_median": round(float(np.median(dcr_test)), 4),
        "exact_duplicates": exact_duplicates,
        "exact_duplicate_pct": round(exact_duplicates / len(syn_df) * 100, 4),
        "near_duplicates": near_duplicates,
        "near_duplicate_pct": round(near_duplicates / len(syn_df) * 100, 4),
        "dcr_train_array": dcr_train,
        "dcr_test_array": dcr_test
    }
