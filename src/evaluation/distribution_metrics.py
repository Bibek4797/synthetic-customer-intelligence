"""
src/evaluation/distribution_metrics.py
--------------------------------------
Multivariate Distribution & Correlation Matrix Distance Metrics.

Computes:
1. Pearson linear correlation matrix difference (Frobenius norm & L1 MAE).
2. Spearman rank correlation matrix difference.
3. Cramér's V categorical association matrix difference.
"""

import numpy as np
import pandas as pd
from scipy import stats


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Computes Cramér's V statistic for two categorical series."""
    ct = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.sum().sum()
    phi2 = chi2 / n
    r, k = ct.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    if min((kcorr - 1), (rcorr - 1)) == 0:
        return 0.0
    return float(np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1))))


def compute_cramers_matrix(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """Computes full Cramér's V categorical association matrix."""
    matrix = pd.DataFrame(index=cat_cols, columns=cat_cols, dtype=float)
    for c1 in cat_cols:
        for c2 in cat_cols:
            matrix.loc[c1, c2] = cramers_v(df[c1], df[c2])
    return matrix.astype(float)


def compute_matrix_difference(mat_real: pd.DataFrame, mat_syn: pd.DataFrame) -> tuple[float, float]:
    """
    Computes Frobenius norm distance and Mean Absolute Error (L1) distance
    between two symmetric correlation matrices.
    """
    diff = mat_real.values - mat_syn.values
    frobenius_norm = float(np.linalg.norm(diff, ord="fro"))
    l1_mae = float(np.mean(np.abs(diff)))
    return frobenius_norm, l1_mae


def evaluate_multivariate_similarity(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                                       num_cols: list, cat_cols: list) -> dict:
    """
    Evaluates multivariate correlation structure similarity across
    Pearson, Spearman, and Cramér's V matrices.
    """
    # 1. Pearson Correlation
    real_pearson = real_df[num_cols].corr(method="pearson")
    syn_pearson = syn_df[num_cols].corr(method="pearson")
    p_frob, p_l1 = compute_matrix_difference(real_pearson, syn_pearson)
    
    # 2. Spearman Correlation
    real_spearman = real_df[num_cols].corr(method="spearman")
    syn_spearman = syn_df[num_cols].corr(method="spearman")
    s_frob, s_l1 = compute_matrix_difference(real_spearman, syn_spearman)
    
    # 3. Cramér's V Categorical Association
    all_cats = cat_cols + ["Churn"] if "Churn" in real_df.columns and "Churn" not in cat_cols else cat_cols
    real_cramers = compute_cramers_matrix(real_df, all_cats)
    syn_cramers = compute_cramers_matrix(syn_df, all_cats)
    c_frob, c_l1 = compute_matrix_difference(real_cramers, syn_cramers)
    
    return {
        "pearson_frobenius": round(p_frob, 4),
        "pearson_l1_mae": round(p_l1, 4),
        "spearman_frobenius": round(s_frob, 4),
        "spearman_l1_mae": round(s_l1, 4),
        "cramers_v_frobenius": round(c_frob, 4),
        "cramers_v_l1_mae": round(c_l1, 4),
        "matrices": {
            "real_pearson": real_pearson, "syn_pearson": syn_pearson,
            "real_spearman": real_spearman, "syn_spearman": syn_spearman,
            "real_cramers": real_cramers, "syn_cramers": syn_cramers
        }
    }
