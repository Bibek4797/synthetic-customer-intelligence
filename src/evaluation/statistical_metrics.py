"""
src/evaluation/statistical_metrics.py
--------------------------------------
Univariate Statistical Similarity Metrics.

Includes:
1. Kolmogorov-Smirnov (KS) Test & Wasserstein Distance for continuous features.
2. Total Variation Distance (TVD) & Jensen-Shannon (JS) Divergence for categorical features.
3. Summary stats (mean, std, median, skewness) delta evaluations.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon


def compute_ks_statistic(real_series: pd.Series, syn_series: pd.Series) -> tuple[float, float]:
    """Computes Kolmogorov-Smirnov 2-sample test statistic and p-value."""
    res = stats.ks_2samp(real_series.dropna(), syn_series.dropna())
    return float(res.statistic), float(res.pvalue)


def compute_wasserstein_distance(real_series: pd.Series, syn_series: pd.Series) -> float:
    """Computes 1D Wasserstein distance (Earth Mover's distance)."""
    return float(stats.wasserstein_distance(real_series.dropna(), syn_series.dropna()))


def compute_tvd(real_series: pd.Series, syn_series: pd.Series) -> float:
    """
    Computes Total Variation Distance (TVD) for categorical features:
    TVD = 0.5 * sum(|P(x) - Q(x)|)
    """
    all_cats = list(set(real_series.unique()).union(set(syn_series.unique())))
    real_counts = real_series.value_counts(normalize=True).reindex(all_cats, fill_value=0.0)
    syn_counts = syn_series.value_counts(normalize=True).reindex(all_cats, fill_value=0.0)
    
    tvd = 0.5 * np.sum(np.abs(real_counts.values - syn_counts.values))
    return float(tvd)


def compute_js_divergence(real_series: pd.Series, syn_series: pd.Series) -> float:
    """Computes Jensen-Shannon divergence for categorical distributions."""
    all_cats = list(set(real_series.unique()).union(set(syn_series.unique())))
    real_probs = real_series.value_counts(normalize=True).reindex(all_cats, fill_value=0.0).values
    syn_probs = syn_series.value_counts(normalize=True).reindex(all_cats, fill_value=0.0).values
    
    # Avoid zero probabilities for JS computation
    real_probs = np.maximum(real_probs, 1e-12)
    syn_probs = np.maximum(syn_probs, 1e-12)
    
    js_dist = jensenshannon(real_probs, syn_probs)
    return float(js_dist ** 2)


def evaluate_univariate_similarity(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                                     num_cols: list, cat_cols: list) -> dict:
    """
    Evaluates univariate statistical similarity across all features.
    Returns summary metrics dictionary.
    """
    ks_stats = []
    wasserstein_dists = []
    tvds = []
    js_divs = []
    
    # Continuous Features
    num_metrics = {}
    for col in num_cols:
        ks_stat, ks_p = compute_ks_statistic(real_df[col], syn_df[col])
        w_dist = compute_wasserstein_distance(real_df[col], syn_df[col])
        
        ks_stats.append(ks_stat)
        wasserstein_dists.append(w_dist)
        
        num_metrics[col] = {
            "ks_stat": round(ks_stat, 4),
            "ks_pvalue": float(ks_p),
            "wasserstein": round(w_dist, 4),
            "real_mean": round(float(real_df[col].mean()), 2),
            "syn_mean": round(float(syn_df[col].mean()), 2),
            "real_std": round(float(real_df[col].std()), 2),
            "syn_std": round(float(syn_df[col].std()), 2)
        }
        
    # Categorical Features
    cat_metrics = {}
    for col in cat_cols:
        tvd = compute_tvd(real_df[col], syn_df[col])
        js_div = compute_js_divergence(real_df[col], syn_df[col])
        
        tvds.append(tvd)
        js_divs.append(js_div)
        
        cat_metrics[col] = {
            "tvd": round(tvd, 4),
            "js_div": round(js_div, 4)
        }
        
    avg_ks = float(np.mean(ks_stats))
    avg_wasserstein = float(np.mean(wasserstein_dists))
    avg_tvd = float(np.mean(tvds))
    avg_js = float(np.mean(js_divs))
    
    return {
        "avg_ks_stat": round(avg_ks, 4),
        "avg_wasserstein": round(avg_wasserstein, 4),
        "avg_tvd": round(avg_tvd, 4),
        "avg_js_div": round(avg_js, 4),
        "numerical_details": num_metrics,
        "categorical_details": cat_metrics
    }
