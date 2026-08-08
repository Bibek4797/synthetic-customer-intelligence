"""
src/models/vae/model.py
-----------------------
Custom PyTorch Variational Autoencoder (VAE) for Mixed Tabular Data.

Architectural Highlights:
- Supports mixed continuous and multi-category nominal features.
- Encoder maps input vector x to mean vector mu and log-variance logvar.
- Reparameterization trick enables end-to-end backpropagation via stochastically sampled z.
- Decoder uses a continuous head (Sigmoid) and multi-head Categorical Logit layers (Softmax).
- Loss evaluates MSE for continuous features, Categorical Cross-Entropy for discrete features,
  and KL Divergence against a Gaussian prior N(0, I).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TabularVAE(nn.Module):
    def __init__(self, num_continuous: int, cat_dims: list[int], latent_dim: int = 16,
                 hidden_dims: list[int] = [128, 64]):
        """
        Parameters:
        -----------
        num_continuous : int
            Number of continuous numerical features (scaled to [0, 1]).
        cat_dims : list[int]
            List of category cardinalities for each categorical feature.
        latent_dim : int
            Dimensionality of latent space z.
        hidden_dims : list[int]
            Sizes of hidden layers in encoder/decoder.
        """
        super(TabularVAE, self).__init__()
        
        self.num_continuous = num_continuous
        self.cat_dims = cat_dims
        self.total_cat_dim = sum(cat_dims)
        self.input_dim = num_continuous + self.total_cat_dim
        self.latent_dim = latent_dim
        
        # 1. ENCODER MLP
        encoder_layers = []
        in_dim = self.input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(in_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.LeakyReLU(0.2))
            encoder_layers.append(nn.Dropout(0.1))
            in_dim = h_dim
        
        self.encoder_body = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # 2. DECODER MLP
        decoder_layers = []
        in_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(in_dim, h_dim))
            decoder_layers.append(nn.BatchNorm1d(h_dim))
            decoder_layers.append(nn.LeakyReLU(0.2))
            in_dim = h_dim
            
        self.decoder_body = nn.Sequential(*decoder_layers)
        
        # Output Heads
        # Head for continuous features (Sigmoid forces outputs to [0, 1])
        if num_continuous > 0:
            self.head_num = nn.Sequential(
                nn.Linear(hidden_dims[0], num_continuous),
                nn.Sigmoid()
            )
        else:
            self.head_num = None
            
        # Multi-head output for categorical features
        self.heads_cat = nn.ModuleList([
            nn.Linear(hidden_dims[0], card) for card in cat_dims
        ])

    def encode(self, x: torch.Tensor):
        """Maps input vector x to latent distribution parameters mu and logvar."""
        h = self.encoder_body(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization Trick:
        z = mu + std * eps, where eps ~ N(0, I)
        Pushes stochasticity outside parameter computation graph.
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor):
        """Maps latent vector z to reconstructed feature predictions."""
        h = self.decoder_body(z)
        
        recon_num = self.head_num(h) if self.head_num is not None else None
        recon_cat_logits = [head(h) for head in self.heads_cat]
        
        return recon_num, recon_cat_logits

    def forward(self, x: torch.Tensor):
        """Full forward pass."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_num, recon_cat_logits = self.decode(z)
        return recon_num, recon_cat_logits, mu, logvar

    def loss_function(self, x_num_true: torch.Tensor, x_cat_targets: list[torch.Tensor],
                      recon_num: torch.Tensor, recon_cat_logits: list[torch.Tensor],
                      mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0) -> dict:
        """
        Computes ELBO loss: Total Loss = Reconstruction Loss + beta * KL Divergence
        """
        batch_size = x_num_true.size(0) if x_num_true is not None else x_cat_targets[0].size(0)
        
        # 1. Continuous Reconstruction Loss (MSE)
        if self.num_continuous > 0:
            loss_num = F.mse_loss(recon_num, x_num_true, reduction="sum")
        else:
            loss_num = 0.0
            
        # 2. Categorical Reconstruction Loss (Multi-head Cross Entropy)
        loss_cat = 0.0
        for logits, target in zip(recon_cat_logits, x_cat_targets):
            loss_cat += F.cross_entropy(logits, target, reduction="sum")
            
        recon_loss = loss_num + loss_cat
        
        # 3. KL Divergence: D_KL(N(mu, sigma^2) || N(0, I))
        # -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        total_loss = recon_loss + beta * kl_loss
        
        return {
            "total_loss": total_loss / batch_size,
            "recon_loss": recon_loss / batch_size,
            "kl_loss": kl_loss / batch_size
        }
