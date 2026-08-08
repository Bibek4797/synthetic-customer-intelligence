"""
src/privacy/attribute_disclosure.py
------------------------------------
Attribute Disclosure Risk Evaluation Module.

Evaluates whether an adversary observing K quasi-identifiers (e.g. tenure, MonthlyCharges, Contract,
InternetService, PaymentMethod) can infer sensitive target 'Churn' using the synthetic dataset as a look-up reference.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


def evaluate_attribute_disclosure(real_tr_df: pd.DataFrame, syn_df: pd.DataFrame, seed: int = 42) -> dict:
    """
    Evaluates Attribute Disclosure Risk using KNN (k=1) lookup.
    """
    quasi_num = ["tenure", "MonthlyCharges"]
    quasi_cat = ["Contract", "InternetService", "PaymentMethod"]
    target_col = "Churn"
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), quasi_num),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), quasi_cat)
        ]
    )
    
    # Train 1-NN Lookup model on Synthetic Data
    syn_X = syn_df[quasi_num + quasi_cat]
    syn_y = syn_df[target_col]
    
    pipe = Pipeline([
        ("prep", preprocessor),
        ("knn", KNeighborsClassifier(n_neighbors=1, weights="distance", n_jobs=-1))
    ])
    
    pipe.fit(syn_X, syn_y)
    
    # Query Real Training Records
    real_X = real_tr_df[quasi_num + quasi_cat]
    real_y = real_tr_df[target_col]
    
    pred_y = pipe.predict(real_X)
    
    acc = accuracy_score(real_y, pred_y)
    f1 = f1_score(real_y, pred_y, zero_division=0)
    
    return {
        "attribute_disclosure_accuracy": round(float(acc), 4),
        "attribute_disclosure_f1": round(float(f1), 4)
    }
