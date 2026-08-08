"""
src/models/diffusion/generate.py
--------------------------------
Reverse Ancestral Sampling Generator for Tabular DDPM.

Executes:
1. Loads preprocessor from `experiments/diffusion_preprocessor.joblib`.
2. Loads trained model weights from `experiments/diffusion_model.pt`.
3. Samples initial noise x_T ~ N(0, I).
4. Executes reverse ancestral sampling loop T -> 0.
5. Applies inverse scaling for continuous features and argmax decoding for categoricals.
6. Exports synthetic dataset to `data/synthetic/diffusion_synthetic.csv`.
"""

import os
import sys
import math
import logging
import joblib
import numpy as np
import pandas as pd

import torch
from src.models.diffusion.model import TabularDenoisingMLP
from src.models.diffusion.train import GaussianDiffusionScheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(num_samples: int = 7043,
                            prep_path: str = "experiments/diffusion_preprocessor.joblib",
                            model_path: str = "experiments/diffusion_model.pt",
                            output_path: str = "data/synthetic/diffusion_synthetic.csv",
                            timesteps: int = 1000,
                            hidden_dim: int = 256,
                            time_dim: int = 64,
                            seed: int = 42) -> pd.DataFrame:
    """Generates synthetic dataset via DDPM reverse sampling."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if not os.path.exists(prep_path) or not os.path.exists(model_path):
        logger.error("Model checkpoint or preprocessor metadata not found. Train Diffusion first.")
        sys.exit(1)
        
    meta = joblib.load(prep_path)
    scaler = meta["scaler"]
    ohe = meta["ohe"]
    num_cols = meta["num_cols"]
    cat_cols = meta["cat_cols"]
    num_continuous = meta["num_continuous"]
    total_input_dim = meta["total_input_dim"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = TabularDenoisingMLP(
        input_dim=total_input_dim,
        hidden_dim=hidden_dim,
        time_dim=time_dim
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    scheduler = GaussianDiffusionScheduler(timesteps=timesteps)
    
    logger.info(f"Executing DDPM Reverse Sampling loop (T={timesteps} -> 0) for {num_samples} rows...")
    
    with torch.no_grad():
        x_t = torch.randn(num_samples, total_input_dim, device=device)
        
        for t_idx in reversed(range(timesteps)):
            t_batch = torch.full((num_samples,), t_idx, device=device, dtype=torch.long)
            noise_pred = model(x_t, t_batch)
            
            beta_t = scheduler.betas[t_idx]
            sqrt_alpha_t = math.sqrt(scheduler.alphas[t_idx])
            sqrt_one_minus_alpha_bar_t = scheduler.sqrt_one_minus_alphas_cumprod[t_idx]
            
            # Posterior mean mu_t
            mu_t = (1.0 / sqrt_alpha_t) * (x_t - (beta_t / sqrt_one_minus_alpha_bar_t) * noise_pred)
            
            if t_idx > 0:
                z = torch.randn_like(x_t)
                sigma_t = math.sqrt(scheduler.posterior_variance[t_idx])
                x_t = mu_t + sigma_t * z
            else:
                x_t = mu_t
                
    x_0 = x_t.cpu().numpy()
    
    # 1. Inverse Continuous Features
    x_num = x_0[:, :num_continuous]
    syn_num = scaler.inverse_transform(x_num)
    df_num = pd.DataFrame(syn_num, columns=num_cols)
    
    # 2. Inverse Categorical Features
    x_cat_raw = x_0[:, num_continuous:]
    df_cat_dict = {}
    curr_idx = 0
    
    for i, col in enumerate(cat_cols):
        categories = ohe.categories_[i]
        n_cats = len(categories)
        cat_slice = x_cat_raw[:, curr_idx: curr_idx + n_cats]
        curr_idx += n_cats
        
        class_indices = np.argmax(cat_slice, axis=1)
        df_cat_dict[col] = categories[class_indices]
        
    df_cat = pd.DataFrame(df_cat_dict)
    
    # Combine & reorder columns
    template_df = pd.read_csv("data/processed/telco_churn_cleaned.csv")
    desired_cols = list(template_df.columns)
    
    syn_df = pd.concat([df_num, df_cat], axis=1)[desired_cols]
    
    syn_df["tenure"] = syn_df["tenure"].clip(lower=0.0).round().astype(int)
    syn_df["MonthlyCharges"] = syn_df["MonthlyCharges"].clip(lower=0.0).round(2)
    syn_df["TotalCharges"] = syn_df["TotalCharges"].clip(lower=0.0).round(2)
    syn_df["Churn"] = syn_df["Churn"].astype(int)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    syn_df.to_csv(output_path, index=False)
    logger.info(f"Saved Diffusion synthetic dataset to {output_path} ({syn_df.shape[0]} rows x {syn_df.shape[1]} columns).")
    
    return syn_df


if __name__ == "__main__":
    generate_synthetic_data()
