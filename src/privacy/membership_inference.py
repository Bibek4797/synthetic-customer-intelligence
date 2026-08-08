"""
src/privacy/membership_inference.py
------------------------------------
Membership Inference Attack (MIA) Risk Evaluation Module.

Evaluates whether an adversary can infer if a specific real customer record was part of the model's
training dataset by comparing DCR(x_train -> Syn) vs DCR(x_test -> Syn).

Metric:
MIA ROC-AUC ~ 0.50 -> No membership leakage (Ideal).
MIA ROC-AUC > 0.60 -> Membership vulnerability.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score


def evaluate_membership_inference(real_tr_df: pd.DataFrame, real_test_df: pd.DataFrame,
                                  syn_df: pd.DataFrame, num_cols: list, cat_cols: list) -> dict:
    """
    Computes Membership Inference Attack (MIA) ROC-AUC.
    """
    prep = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
        ]
    )
    
    # Fit scaler/encoder on real training data
    X_train_norm = prep.fit_transform(real_tr_df)
    X_test_norm = prep.transform(real_test_df)
    X_syn_norm = prep.transform(syn_df)
    
    # Nearest Neighbors fit on Synthetic Data
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean", n_jobs=-1)
    nn.fit(X_syn_norm)
    
    dcr_train, _ = nn.kneighbors(X_train_norm)
    dcr_test, _ = nn.kneighbors(X_test_norm)
    
    dcr_tr_vec = dcr_train.flatten()
    dcr_te_vec = dcr_test.flatten()
    
    # Build binary classification: Train = 1, Test = 0
    # Adversary rule: Smaller DCR means higher probability of being in Train -> score = -DCR
    scores_tr = -dcr_tr_vec
    scores_te = -dcr_te_vec
    
    y_true = np.concatenate([np.ones(len(scores_tr)), np.zeros(len(scores_te))])
    y_scores = np.concatenate([scores_tr, scores_te])
    
    mia_auc = float(roc_auc_score(y_true, y_scores))
    
    return {
        "mia_roc_auc": round(mia_auc, 4),
        "mean_dcr_train": round(float(np.mean(dcr_tr_vec)), 4),
        "mean_dcr_test": round(float(np.mean(dcr_te_vec)), 4),
        "median_dcr_train": round(float(np.median(dcr_tr_vec)), 4),
        "median_dcr_test": round(float(np.median(dcr_te_vec)), 4)
    }
