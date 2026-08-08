"""
src/models/diffusion/train.py
------------------------------
Training engine for PyTorch Tabular Denoising Diffusion Probabilistic Model (DDPM).

Executes:
1. Feature normalization to [-1, 1] for continuous and one-hot categorical variables.
2. Saves preprocessor metadata to `experiments/diffusion_preprocessor.joblib`.
3. Constructs linear noise schedule (T=1,000 steps, beta_t in [1e-4, 0.02]).
4. Trains TabularDenoisingMLP to predict added noise epsilon using Adam optimizer.
5. Saves model weights to `experiments/diffusion_model.pt` and loss history to `experiments/diffusion_history.json`.
"""

import os
import sys
import json
import logging
import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from src.models.diffusion.model import TabularDenoisingMLP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Sets reproducible seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GaussianDiffusionScheduler:
    """Manages forward noise addition and reverse sampling hyperparameters."""
    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.timesteps = timesteps
        self.betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        
        # Calculations for forward noise addition x_t = sqrt(alpha_bar)*x_0 + sqrt(1-alpha_bar)*eps
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for reverse sampling posterior mean
        self.sqrt_recip_alphas = np.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward noise addition: x_t = sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*noise."""
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sqrt_alphas_cumprod_t = torch.tensor(self.sqrt_alphas_cumprod[t.cpu().numpy()], device=x_start.device, dtype=torch.float32).unsqueeze(1)
        sqrt_one_minus_alphas_cumprod_t = torch.tensor(self.sqrt_one_minus_alphas_cumprod[t.cpu().numpy()], device=x_start.device, dtype=torch.float32).unsqueeze(1)
        
        x_noisy = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        return x_noisy, noise


def prepare_diffusion_data(df: pd.DataFrame, num_cols: list, cat_cols: list):
    """
    Scales continuous features to [-1, 1] and One-Hot Encodes categorical features into [-1, 1].
    """
    # Continuous Scaler [-1, 1]
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    X_num = scaler.fit_transform(df[num_cols]).astype(np.float32)
    
    # Categorical OneHotEncoder scaled to [-1, 1]
    ohe = OneHotEncoder(sparse_output=False)
    X_cat_raw = ohe.fit_transform(df[cat_cols]).astype(np.float32)
    X_cat = X_cat_raw * 2.0 - 1.0  # Convert {0, 1} to {-1, 1}
    
    X_input = np.hstack([X_num, X_cat])
    
    meta = {
        "scaler": scaler,
        "ohe": ohe,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_dims": [len(cats) for cats in ohe.categories_],
        "num_continuous": len(num_cols),
        "total_input_dim": X_input.shape[1]
    }
    
    return X_input, meta


def train_diffusion(data_path: str = "data/processed/telco_churn_cleaned.csv",
                    timesteps: int = 1000,
                    hidden_dim: int = 256,
                    time_dim: int = 64,
                    batch_size: int = 128,
                    lr: float = 1e-3,
                    epochs: int = 150,
                    patience: int = 25,
                    seed: int = 42):
    """Runs complete PyTorch DDPM training pipeline."""
    set_seed(seed)
    
    df = pd.read_csv(data_path)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in df.columns if c not in num_cols]
    
    X_input, meta = prepare_diffusion_data(df, num_cols, cat_cols)
    
    os.makedirs("experiments", exist_ok=True)
    prep_path = "experiments/diffusion_preprocessor.joblib"
    joblib.dump(meta, prep_path)
    logger.info(f"Saved Diffusion preprocessor to {prep_path} (Total Dim: {meta['total_input_dim']})")
    
    scheduler = GaussianDiffusionScheduler(timesteps=timesteps)
    
    idx_tr, idx_val = train_test_split(np.arange(len(df)), test_size=0.20, random_state=seed)
    
    t_X_tr = torch.tensor(X_input[idx_tr], dtype=torch.float32)
    t_X_val = torch.tensor(X_input[idx_val], dtype=torch.float32)
    
    train_loader = DataLoader(TensorDataset(t_X_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(t_X_val), batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute device: {device}")
    
    model = TabularDenoisingMLP(
        input_dim=meta["total_input_dim"],
        hidden_dim=hidden_dim,
        time_dim=time_dim
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    patience_counter = 0
    model_path = "experiments/diffusion_model.pt"
    
    logger.info(f"Starting Tabular DDPM training for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for (b_x,) in train_loader:
            b_x = b_x.to(device)
            b_size = b_x.size(0)
            
            # Sample random time steps t in [0, T-1]
            t = torch.randint(0, timesteps, (b_size,), device=device).long()
            noise = torch.randn_like(b_x)
            
            x_noisy, _ = scheduler.q_sample(b_x, t, noise)
            
            optimizer.zero_grad()
            noise_pred = model(x_noisy, t)
            
            loss = nn.MSELoss()(noise_pred, noise)
            loss.backward()
            optimizer.step()
            
            tr_loss += loss.item() * b_size
            
        tr_loss /= len(idx_tr)
        
        # --- VALIDATION ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (b_x,) in val_loader:
                b_x = b_x.to(device)
                b_size = b_x.size(0)
                t = torch.randint(0, timesteps, (b_size,), device=device).long()
                noise = torch.randn_like(b_x)
                x_noisy, _ = scheduler.q_sample(b_x, t, noise)
                
                noise_pred = model(x_noisy, t)
                loss = nn.MSELoss()(noise_pred, noise)
                val_loss += loss.item() * b_size
                
        val_loss /= len(idx_val)
        
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:03d}/{epochs} | Train MSE: {tr_loss:.6f} | Val MSE: {val_loss:.6f}")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}. Best Val MSE: {best_val_loss:.6f}")
                break
                
    logger.info(f"Saved best DDPM model weights to {model_path}")
    
    hist_path = "experiments/diffusion_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Saved training history to {hist_path}")
    
    return history, meta, model


if __name__ == "__main__":
    train_diffusion()
