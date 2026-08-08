"""
src/models/vae/generate.py
---------------------------
Synthetic Data Generator for PyTorch Tabular VAE.

Executes:
1. Loads preprocessing metadata from `experiments/vae_preprocessor.joblib`.
2. Loads trained model checkpoint from `experiments/vae_model.pt`.
3. Samples N ~ 7,043 standard normal latent vectors z ~ N(0, I).
4. Decodes latent samples z to continuous predictions and categorical logits.
5. Applies inverse scaling (MinMaxScaler) and inverse label decoding (LabelEncoder/argmax).
6. Exports generated synthetic dataset to `data/synthetic/vae_synthetic.csv`.
"""

import os
import sys
import logging
import joblib
import numpy as np
import pandas as pd

import torch
from src.models.vae.model import TabularVAE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(num_samples: int = 7043,
                            prep_path: str = "experiments/vae_preprocessor.joblib",
                            model_path: str = "experiments/vae_model.pt",
                            output_path: str = "data/synthetic/vae_synthetic.csv",
                            latent_dim: int = 16,
                            hidden_dims: list = [128, 64],
                            seed: int = 42) -> pd.DataFrame:
    """Generates synthetic dataset from trained Tabular VAE."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if not os.path.exists(prep_path) or not os.path.exists(model_path):
        logger.error("Model checkpoint or preprocessor metadata not found. Train VAE first.")
        sys.exit(1)
        
    meta = joblib.load(prep_path)
    scaler = meta["scaler"]
    label_encoders = meta["label_encoders"]
    num_cols = meta["num_cols"]
    cat_cols = meta["cat_cols"]
    cat_dims = meta["cat_dims"]
    num_continuous = meta["num_continuous"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = TabularVAE(
        num_continuous=num_continuous,
        cat_dims=cat_dims,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    logger.info(f"Sampling {num_samples} latent vectors z ~ N(0, I) ...")
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim, device=device)
        recon_num, recon_cat_logits = model.decode(z)
        
    # 1. Inverse Continuous Features
    if num_continuous > 0 and recon_num is not None:
        recon_num_np = recon_num.cpu().numpy()
        syn_num = scaler.inverse_transform(recon_num_np)
        df_num = pd.DataFrame(syn_num, columns=num_cols)
    else:
        df_num = pd.DataFrame()
        
    # 2. Inverse Categorical Features (Argmax per categorical head)
    df_cat_dict = {}
    for i, col in enumerate(cat_cols):
        logits = recon_cat_logits[i].cpu()
        class_indices = torch.argmax(logits, dim=1).numpy()
        le = label_encoders[col]
        syn_categories = le.inverse_transform(class_indices)
        df_cat_dict[col] = syn_categories
        
    df_cat = pd.DataFrame(df_cat_dict)
    
    # 3. Combine into final DataFrame matching original schema order
    raw_df_template = pd.read_csv("data/processed/telco_churn_cleaned.csv")
    desired_columns = list(raw_df_template.columns)
    
    df_syn_combined = pd.concat([df_num, df_cat], axis=1)
    df_syn = df_syn_combined[desired_columns]
    
    # Enforce data domain boundaries (e.g. non-negative tenure and charges)
    df_syn["tenure"] = df_syn["tenure"].clip(lower=0.0).round().astype(int)
    df_syn["MonthlyCharges"] = df_syn["MonthlyCharges"].clip(lower=0.0).round(2)
    df_syn["TotalCharges"] = df_syn["TotalCharges"].clip(lower=0.0).round(2)
    df_syn["Churn"] = df_syn["Churn"].astype(int)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_syn.to_csv(output_path, index=False)
    logger.info(f"Saved synthetic dataset to {output_path} ({df_syn.shape[0]} rows x {df_syn.shape[1]} columns).")
    
    return df_syn


if __name__ == "__main__":
    generate_synthetic_data()
