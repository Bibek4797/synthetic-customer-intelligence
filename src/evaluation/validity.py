"""
src/evaluation/validity.py
---------------------------
Domain Validity & Structural Constraint Checking Module.

Evaluates:
1. Numerical range boundary violations (e.g. tenure, MonthlyCharges, TotalCharges).
2. Categorical level set adherence (no invented category strings).
3. Multi-way structural domain constraints:
   - InternetService == 'No' -> OnlineSecurity, OnlineBackup, DeviceProtection,
     TechSupport, StreamingTV, StreamingMovies MUST all equal 'No internet service'.
   - PhoneService == 'No' -> MultipleLines MUST equal 'No phone service'.
4. Returns composite Validity Score in [0, 1] (percentage of 100% valid records).
"""

import numpy as np
import pandas as pd


def evaluate_domain_validity(real_df: pd.DataFrame, syn_df: pd.DataFrame) -> dict:
    """
    Evaluates validity of synthetic records against domain rules and structural constraints.
    """
    n_rows = len(syn_df)
    
    # 1. Range Violations
    tenure_valid = (syn_df["tenure"] >= 0) & (syn_df["tenure"] <= 72)
    monthly_valid = (syn_df["MonthlyCharges"] >= 18.0) & (syn_df["MonthlyCharges"] <= 120.0)
    total_valid = (syn_df["TotalCharges"] >= 0.0) & (syn_df["TotalCharges"] <= 9000.0)
    churn_valid = syn_df["Churn"].isin([0, 1])
    
    range_mask = tenure_valid & monthly_valid & total_valid & churn_valid
    
    # 2. Categorical Level Set Violations
    cat_cols = [c for c in real_df.columns if c not in ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
    cat_mask = pd.Series(True, index=syn_df.index)
    
    for col in cat_cols:
        allowed = set(real_df[col].unique())
        is_valid = syn_df[col].isin(allowed)
        cat_mask = cat_mask & is_valid
        
    # 3. Structural Conditional Constraints
    # Constraint A: InternetService == 'No' -> Add-ons MUST be 'No internet service'
    no_internet_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    no_internet_mask = pd.Series(True, index=syn_df.index)
    
    no_int_rows = syn_df["InternetService"] == "No"
    for col in no_internet_cols:
        if col in syn_df.columns:
            invalid_addon = no_int_rows & (syn_df[col] != "No internet service")
            no_internet_mask = no_internet_mask & (~invalid_addon)
            
    # Constraint B: PhoneService == 'No' -> MultipleLines MUST be 'No phone service'
    no_phone_rows = syn_df["PhoneService"] == "No"
    invalid_phone = no_phone_rows & (syn_df["MultipleLines"] != "No phone service")
    no_phone_mask = ~invalid_phone
    
    struct_mask = no_internet_mask & no_phone_mask
    
    # Composite Validity: Record must pass Range, Categorical Levels, AND Structural Constraints
    valid_mask = range_mask & cat_mask & struct_mask
    valid_count = int(valid_mask.sum())
    validity_score = float(valid_count / n_rows)
    
    return {
        "total_rows": n_rows,
        "valid_rows": valid_count,
        "validity_score": round(validity_score, 4),
        "validity_pct": round(validity_score * 100, 2),
        "range_valid_pct": round(float(range_mask.mean() * 100), 2),
        "cat_level_valid_pct": round(float(cat_mask.mean() * 100), 2),
        "structural_constraint_valid_pct": round(float(struct_mask.mean() * 100), 2)
    }
