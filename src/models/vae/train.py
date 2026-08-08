"""
src/models/vae/train.py
------------------------
Training engine for PyTorch Tabular VAE.

Executes:
1. Feature scaling (MinMaxScaler for continuous) and integer label encoding for categoricals.
2. Saves preprocessing pipelines and slice metadata to `experiments/vae_preprocessor.joblib`.
3. Sets up PyTorch DataLoaders with 80/20 train/validation split.
4. Executes VAE training loop with Adam optimizer, KL annealing, and early stopping.
5. Saves model weights to `experiments/vae_model.pt` and loss history to `experiments/vae_history.json`.
"""

import os
import sys
import json
import logging
import joblib
import numpy as np
import pandas as pd

import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from src.models.vae.model import TabularVAE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Sets reproducible random seeds across Python, NumPy, and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_vae_data(df: pd.DataFrame, num_cols: list, cat_cols: list):
    """
    Preprocesses tabular data for VAE training.
    Continuous features -> MinMaxScaler [0, 1]
    Categorical features -> OneHotEncoder for input, LabelEncoder for target losses.
    """
    # 1. Fit Continuous Scaler
    scaler = MinMaxScaler()
    X_num = scaler.fit_transform(df[num_cols]).astype(np.float32)
    
    # 2. Fit Categorical OneHotEncoder & LabelEncoders
    ohe = OneHotEncoder(sparse_output=False)
    X_cat_ohe = ohe.fit_transform(df[cat_cols]).astype(np.float32)
    
    label_encoders = {}
    cat_targets = []
    cat_dims = []
    
    for col in cat_cols:
        le = LabelEncoder()
        target_indices = le.fit_transform(df[col])
        label_encoders[col] = le
        cat_targets.append(target_indices)
        cat_dims.append(len(le.classes_))
        
    X_cat_targets = np.column_stack(cat_targets).astype(np.int64)
    
    # Concatenate continuous + OHE for full input vector
    X_input = np.hstack([X_num, X_cat_ohe])
    
    preprocessor_meta = {
        "scaler": scaler,
        "ohe": ohe,
        "label_encoders": label_encoders,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_dims": cat_dims,
        "num_continuous": len(num_cols),
        "total_input_dim": X_input.shape[1]
    }
    
    return X_input, X_num, X_cat_targets, preprocessor_meta


def train_vae(data_path: str = "data/processed/telco_churn_cleaned.csv",
              latent_dim: int = 16,
              hidden_dims: list = [128, 64],
              batch_size: int = 64,
              lr: float = 1e-3,
              epochs: int = 150,
              patience: int = 20,
              seed: int = 42):
    """Runs complete VAE model training pipeline."""
    set_seed(seed)
    
    df = pd.read_csv(data_path)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in df.columns if c not in num_cols]
    
    X_input, X_num, X_cat_targets, meta = prepare_vae_data(df, num_cols, cat_cols)
    
    os.makedirs("experiments", exist_ok=True)
    prep_path = "experiments/vae_preprocessor.joblib"
    joblib.dump(meta, prep_path)
    logger.info(f"Saved VAE preprocessing metadata to {prep_path}")
    
    # Train/Validation Split
    indices = np.arange(len(df))
    idx_train, idx_val = train_test_split(indices, test_size=0.20, random_state=seed)
    
    # PyTorch Datasets
    t_X_input_tr = torch.tensor(X_input[idx_train], dtype=torch.float32)
    t_X_num_tr = torch.tensor(X_num[idx_train], dtype=torch.float32)
    t_X_cat_tr = torch.tensor(X_cat_targets[idx_train], dtype=torch.long)
    
    t_X_input_val = torch.tensor(X_input[idx_val], dtype=torch.float32)
    t_X_num_val = torch.tensor(X_num[idx_val], dtype=torch.float32)
    t_X_cat_val = torch.tensor(X_cat_targets[idx_val], dtype=torch.long)
    
    train_ds = TensorDataset(t_X_input_tr, t_X_num_tr, t_X_cat_tr)
    val_ds = TensorDataset(t_X_input_val, t_X_num_val, t_X_cat_val)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    # Model Initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute device: {device}")
    
    model = TabularVAE(
        num_continuous=meta["num_continuous"],
        cat_dims=meta["cat_dims"],
        latent_dim=latent_dim,
        hidden_dims=hidden_dims
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    history = {
        "train_total_loss": [], "train_recon_loss": [], "train_kl_loss": [],
        "val_total_loss": [], "val_recon_loss": [], "val_kl_loss": []
    }
    
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = "experiments/vae_model.pt"
    
    logger.info(f"Starting VAE training for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        # KL Annealing schedule (linear warm-up over first 30 epochs)
        beta = min(1.0, epoch / 30.0)
        
        # --- TRAIN LOOP ---
        model.train()
        tr_tot, tr_rec, tr_kl = 0.0, 0.0, 0.0
        for batch_in, batch_num, batch_cat in train_loader:
            batch_in = batch_in.to(device)
            batch_num = batch_num.to(device)
            cat_targets_list = [batch_cat[:, i].to(device) for i in range(batch_cat.size(1))]
            
            optimizer.zero_grad()
            recon_num, recon_cat_logits, mu, logvar = model(batch_in)
            loss_dict = model.loss_function(batch_num, cat_targets_list, recon_num, recon_cat_logits, mu, logvar, beta=beta)
            
            loss_dict["total_loss"].backward()
            optimizer.step()
            
            tr_tot += loss_dict["total_loss"].item() * batch_in.size(0)
            tr_rec += loss_dict["recon_loss"].item() * batch_in.size(0)
            tr_kl += loss_dict["kl_loss"].item() * batch_in.size(0)
            
        n_tr = len(idx_train)
        tr_tot /= n_tr; tr_rec /= n_tr; tr_kl /= n_tr
        
        # --- VALIDATION LOOP ---
        model.eval()
        val_tot, val_rec, val_kl = 0.0, 0.0, 0.0
        with torch.no_grad():
            for batch_in, batch_num, batch_cat in val_loader:
                batch_in = batch_in.to(device)
                batch_num = batch_num.to(device)
                cat_targets_list = [batch_cat[:, i].to(device) for i in range(batch_cat.size(1))]
                
                recon_num, recon_cat_logits, mu, logvar = model(batch_in)
                loss_dict = model.loss_function(batch_num, cat_targets_list, recon_num, recon_cat_logits, mu, logvar, beta=beta)
                
                val_tot += loss_dict["total_loss"].item() * batch_in.size(0)
                val_rec += loss_dict["recon_loss"].item() * batch_in.size(0)
                val_kl += loss_dict["kl_loss"].item() * batch_in.size(0)
                
        n_val = len(idx_val)
        val_tot /= n_val; val_rec /= n_val; val_kl /= n_val
        
        history["train_total_loss"].append(tr_tot)
        history["train_recon_loss"].append(tr_rec)
        history["train_kl_loss"].append(tr_kl)
        history["val_total_loss"].append(val_tot)
        history["val_recon_loss"].append(val_rec)
        history["val_kl_loss"].append(val_kl)
        
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:03d}/{epochs} | Train Loss: {tr_tot:.4f} (Recon: {tr_rec:.4f}, KL: {tr_kl:.4f}) | Val Loss: {val_tot:.4f} (Recon: {val_rec:.4f}, KL: {val_kl:.4f})")
            
        # Early Stopping check
        if val_tot < best_val_loss:
            best_val_loss = val_tot
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.4f}")
                break
                
    logger.info(f"Saved best VAE model state dict to {best_model_path}")
    
    # Save History JSON
    hist_path = "experiments/vae_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Saved training history to {hist_path}")
    
    return history, meta, model


if __name__ == "__main__":
    train_vae()
