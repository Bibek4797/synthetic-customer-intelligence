"""
src/models/gan/generate.py
---------------------------
Synthetic Data Generator for CTGAN / Tabular Conditional WGAN-GP.

Executes:
1. Loads transformer metadata from `experiments/ctgan_transformer.joblib`.
2. Loads trained Generator weights from `experiments/ctgan_model.pt`.
3. Samples N = 7,043 latent noise vectors z ~ N(0, I) and condition vectors c.
4. Generates transformed features through Generator.
5. Applies inverse Mode-Specific Normalization (VGM) and One-Hot decoding.
6. Exports generated synthetic dataset to `data/synthetic/ctgan_synthetic.csv`.
"""

import os
import sys
import logging
import joblib
import numpy as np
import pandas as pd

import torch
from src.models.gan.data_transformer import DataTransformer
from src.models.gan.model import TabularGenerator
from src.models.gan.train import CondVectorSampler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(num_samples: int = 7043,
                            prep_path: str = "experiments/ctgan_transformer.joblib",
                            model_path: str = "experiments/ctgan_model.pt",
                            output_path: str = "data/synthetic/ctgan_synthetic.csv",
                            seed: int = 42) -> pd.DataFrame:
    """Generates synthetic dataset using trained CTGAN Generator."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if not os.path.exists(prep_path) or not os.path.exists(model_path):
        logger.error("Model checkpoint or transformer metadata not found. Train CTGAN first.")
        sys.exit(1)
        
    dt = joblib.load(prep_path)
    checkpoint = torch.load(model_path, map_location="cpu")
    
    embedding_dim = checkpoint["embedding_dim"]
    cond_dim = checkpoint["cond_dim"]
    output_dim = checkpoint["output_dim"]
    hidden_dim = checkpoint["hidden_dim"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    generator = TabularGenerator(
        embedding_dim=embedding_dim,
        cond_dim=cond_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        output_info=dt.output_info
    ).to(device)
    
    generator.load_state_dict(checkpoint["generator_state"])
    generator.eval()
    
    cond_sampler = CondVectorSampler(dt)
    
    logger.info(f"Sampling {num_samples} synthetic rows using CTGAN Generator...")
    
    batch_size = 500
    generated_chunks = []
    
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            cur_b = min(batch_size, num_samples - i)
            z = torch.randn(cur_b, embedding_dim, device=device)
            c, _ = cond_sampler.sample_cond_vector(cur_b)
            c = c.to(device)
            
            fake_trans = generator(z, c)
            generated_chunks.append(fake_trans.cpu().numpy())
            
    syn_data_trans = np.vstack(generated_chunks)
    
    # Apply inverse Mode-Specific Normalization
    syn_df = dt.inverse_transform(syn_data_trans)
    
    # Enforce schema ordering & bounds
    template_df = pd.read_csv("data/processed/telco_churn_cleaned.csv")
    desired_cols = list(template_df.columns)
    syn_df = syn_df[desired_cols]
    
    syn_df["tenure"] = syn_df["tenure"].clip(lower=0.0).round().astype(int)
    syn_df["MonthlyCharges"] = syn_df["MonthlyCharges"].clip(lower=0.0).round(2)
    syn_df["TotalCharges"] = syn_df["TotalCharges"].clip(lower=0.0).round(2)
    syn_df["Churn"] = syn_df["Churn"].astype(int)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    syn_df.to_csv(output_path, index=False)
    logger.info(f"Saved CTGAN synthetic dataset to {output_path} ({syn_df.shape[0]} rows x {syn_df.shape[1]} columns).")
    
    return syn_df


if __name__ == "__main__":
    generate_synthetic_data()
