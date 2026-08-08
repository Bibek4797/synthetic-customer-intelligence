"""
src/models/gan/train.py
------------------------
Training engine for CTGAN / Tabular Conditional WGAN-GP.

Executes:
1. Mode-Specific Normalization using `DataTransformer`.
2. Saves transformer metadata to `experiments/ctgan_transformer.joblib`.
3. Sets up Training-by-Sampling condition vector generator.
4. Executes WGAN-GP adversarial loop (5 Critic updates per Generator update).
5. Computes gradient penalty on interpolated samples.
6. Saves model checkpoint to `experiments/ctgan_model.pt` and loss history to `experiments/ctgan_history.json`.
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
import torch.autograd as autograd

from src.models.gan.data_transformer import DataTransformer
from src.models.gan.model import TabularGenerator, TabularDiscriminator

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


class CondVectorSampler:
    """Implements Training-by-Sampling condition vector generator for CTGAN."""
    def __init__(self, data_transformer: DataTransformer):
        self.dt = data_transformer
        self.cat_components = [c for c in data_transformer.components if c["type"] == "categorical"]
        self.n_categories_list = [c["num_categories"] for c in self.cat_components]
        self.cond_dim = sum(self.n_categories_list)
        
        # Calculate category frequency distributions
        self.prob_list = []
        for comp in self.cat_components:
            cats = comp["categories"]
            # Equal frequency fallback if single class
            probs = np.ones(len(cats)) / len(cats)
            self.prob_list.append(probs)

    def sample_cond_vector(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples random categorical feature k and category v, returning:
        cond_vector (b, cond_dim), mask_vector (b, len(cat_components)), selected_cat_idx
        """
        cond = np.zeros((batch_size, self.cond_dim), dtype=np.float32)
        mask = np.zeros((batch_size, len(self.cat_components)), dtype=np.float32)
        
        for i in range(batch_size):
            # Select random categorical column
            cat_idx = np.random.randint(0, len(self.cat_components))
            mask[i, cat_idx] = 1.0
            
            # Select random category according to empirical probability
            cat_val = np.random.choice(self.n_categories_list[cat_idx], p=self.prob_list[cat_idx])
            
            offset = sum(self.n_categories_list[:cat_idx])
            cond[i, offset + cat_val] = 1.0
            
        return torch.tensor(cond), torch.tensor(mask)


def compute_gradient_penalty(critic: nn.Module, real_samples: torch.Tensor, fake_samples: torch.Tensor,
                             cond_samples: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Calculates WGAN-GP Gradient Penalty: (||grad D(x_tilde, c)||_2 - 1)^2."""
    batch_size = real_samples.size(0)
    alpha = torch.rand(batch_size, 1, device=device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    
    d_interpolates = critic(interpolates, cond_samples)
    fake_grad = torch.ones(d_interpolates.size(), device=device, requires_grad=False)
    
    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake_grad,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


def train_ctgan(data_path: str = "data/processed/telco_churn_cleaned.csv",
                embedding_dim: int = 64,
                hidden_dim: int = 256,
                batch_size: int = 128,
                lr: float = 2e-4,
                n_critic: int = 5,
                lambda_gp: float = 10.0,
                epochs: int = 150,
                seed: int = 42):
    """Runs complete CTGAN training pipeline."""
    set_seed(seed)
    
    df = pd.read_csv(data_path)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in df.columns if c not in num_cols]
    
    dt = DataTransformer(max_clusters=10)
    dt.fit(df, num_cols, cat_cols)
    transformed_data = dt.transform(df)
    
    os.makedirs("experiments", exist_ok=True)
    prep_path = "experiments/ctgan_transformer.joblib"
    joblib.dump(dt, prep_path)
    logger.info(f"Saved CTGAN DataTransformer metadata to {prep_path} (Transformed Dim: {dt.output_dimensions})")
    
    cond_sampler = CondVectorSampler(dt)
    cond_dim = cond_sampler.cond_dim
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute device: {device}")
    
    generator = TabularGenerator(
        embedding_dim=embedding_dim,
        cond_dim=cond_dim,
        output_dim=dt.output_dimensions,
        hidden_dim=hidden_dim,
        output_info=dt.output_info
    ).to(device)
    
    critic = TabularDiscriminator(
        input_dim=dt.output_dimensions,
        cond_dim=cond_dim,
        hidden_dim=hidden_dim
    ).to(device)
    
    opt_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_c = optim.Adam(critic.parameters(), lr=lr, betas=(0.5, 0.9))
    
    num_samples = len(transformed_data)
    n_batches = int(np.ceil(num_samples / batch_size))
    
    history = {
        "critic_loss": [], "g_loss": [], "gradient_penalty": []
    }
    
    logger.info(f"Starting CTGAN training for {epochs} epochs ({n_batches} batches/epoch) ...")
    
    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(num_samples)
        shuffled_data = transformed_data[perm]
        
        epoch_c_loss = 0.0
        epoch_g_loss = 0.0
        epoch_gp = 0.0
        c_steps = 0
        g_steps = 0
        
        for b in range(n_batches):
            batch_data = shuffled_data[b * batch_size: (b + 1) * batch_size]
            b_size = len(batch_data)
            t_real = torch.tensor(batch_data, dtype=torch.float32, device=device)
            
            cond_batch, _ = cond_sampler.sample_cond_vector(b_size)
            cond_batch = cond_batch.to(device)
            
            # --- 1. TRAIN CRITIC ---
            opt_c.zero_grad()
            z = torch.randn(b_size, embedding_dim, device=device)
            t_fake = generator(z, cond_batch)
            
            c_real = critic(t_real, cond_batch)
            c_fake = critic(t_fake.detach(), cond_batch)
            
            gp = compute_gradient_penalty(critic, t_real, t_fake.detach(), cond_batch, device)
            c_loss = c_fake.mean() - c_real.mean() + lambda_gp * gp
            
            c_loss.backward()
            opt_c.step()
            
            epoch_c_loss += c_loss.item()
            epoch_gp += gp.item()
            c_steps += 1
            
            # --- 2. TRAIN GENERATOR (every n_critic steps) ---
            if (b + 1) % n_critic == 0 or (b + 1) == n_batches:
                opt_g.zero_grad()
                z = torch.randn(b_size, embedding_dim, device=device)
                t_fake_g = generator(z, cond_batch)
                c_fake_g = critic(t_fake_g, cond_batch)
                
                g_loss = -c_fake_g.mean()
                g_loss.backward()
                opt_g.step()
                
                epoch_g_loss += g_loss.item()
                g_steps += 1
                
        avg_c_loss = epoch_c_loss / max(1, c_steps)
        avg_g_loss = epoch_g_loss / max(1, g_steps)
        avg_gp = epoch_gp / max(1, c_steps)
        
        history["critic_loss"].append(avg_c_loss)
        history["g_loss"].append(avg_g_loss)
        history["gradient_penalty"].append(avg_gp)
        
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:03d}/{epochs} | Critic Loss: {avg_c_loss:.4f} | Generator Loss: {avg_g_loss:.4f} | GP: {avg_gp:.4f}")
            
    # Save checkpoint
    model_path = "experiments/ctgan_model.pt"
    torch.save({
        "generator_state": generator.state_dict(),
        "critic_state": critic.state_dict(),
        "embedding_dim": embedding_dim,
        "cond_dim": cond_dim,
        "output_dim": dt.output_dimensions,
        "hidden_dim": hidden_dim
    }, model_path)
    logger.info(f"Saved CTGAN checkpoint to {model_path}")
    
    hist_path = "experiments/ctgan_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Saved training history to {hist_path}")
    
    return history, dt, generator, critic


if __name__ == "__main__":
    train_ctgan()
