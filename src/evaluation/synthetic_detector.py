"""
src/evaluation/synthetic_detector.py
------------------------------------
Machine Learning Discriminability / Synthetic Detector Module.

Trains binary classification models (Random Forest, Logistic Regression)
to distinguish REAL data (label = 0) from SYNTHETIC data (label = 1).

Key Metrics:
- Discriminator ROC-AUC: Score of ~0.50 indicates high synthetic quality (indistinguishable).
  Score of ~1.00 indicates synthetic data is easily distinguishable from real data.
- Feature Discriminability: Identifies which specific features leak synthetic artifacts.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score


def evaluate_synthetic_discriminability(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                                         num_cols: list, cat_cols: list, seed: int = 42) -> dict:
    """
    Trains ML Discriminator to distinguish Real (0) vs Synthetic (1) data.
    """
    real_sample = real_df.copy()
    syn_sample = syn_df.copy()
    
    # Subsample to equal sizes if needed
    n = min(len(real_sample), len(syn_sample))
    real_sample = real_sample.sample(n=n, random_state=seed)
    syn_sample = syn_sample.sample(n=n, random_state=seed)
    
    real_sample["target_det"] = 0
    syn_sample["target_det"] = 1
    
    combined_df = pd.concat([real_sample, syn_sample], ignore_index=True)
    X = combined_df.drop(columns=["target_det"])
    y = combined_df["target_det"]
    
    all_num = [c for c in num_cols if c in X.columns]
    all_cat = [c for c in X.columns if c not in all_num]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), all_num),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), all_cat)
        ]
    )
    
    # Random Forest Discriminator
    rf_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=-1))
    ])
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_res = cross_validate(rf_pipe, X, y, cv=cv, scoring=["roc_auc", "accuracy", "f1"], n_jobs=-1)
    
    rf_pipe.fit(X, y)
    
    # Feature importances for discriminability analysis
    cat_enc = rf_pipe.named_steps["prep"].named_transformers_["cat"]
    feat_names = all_num + list(cat_enc.get_feature_names_out(all_cat))
    importances = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
    
    top_distinguishers = importances.head(5).round(4).to_dict()
    
    det_roc_auc = float(np.mean(cv_res["test_roc_auc"]))
    det_accuracy = float(np.mean(cv_res["test_accuracy"]))
    det_f1 = float(np.mean(cv_res["test_f1"]))
    
    return {
        "detection_roc_auc": round(det_roc_auc, 4),
        "detection_accuracy": round(det_accuracy, 4),
        "detection_f1": round(det_f1, 4),
        "top_discriminative_features": top_distinguishers
    }
