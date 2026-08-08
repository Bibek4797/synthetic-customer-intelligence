"""
src/models/diffusion/model.py
------------------------------
PyTorch Denoising Diffusion Probabilistic Model (DDPM) Architecture for Tabular Data.

Includes:
1. SinusoidalPosEmb: Encodes discrete diffusion time steps t into continuous frequency embeddings.
2. TabularDenoisingMLP: Deep Residual MLP predicting injected Gaussian noise epsilon_theta(x_t, t).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal Positional / Time Step Embedding."""
    def __init__(self, dim: int):
        super(SinusoidalPosEmb, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x.unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)
        return emb


class TabularDenoisingMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, time_dim: int = 64):
        """
        Parameters:
        -----------
        input_dim : int
            Transformed continuous + One-Hot tabular feature dimension.
        hidden_dim : int
            Hidden layer dimension.
        time_dim : int
            Time step embedding dimension.
        """
        super(TabularDenoisingMLP, self).__init__()
        self.input_dim = input_dim
        
        # Time MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim)
        )
        
        # Layer 1
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.t_proj1 = nn.Linear(time_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act1 = nn.Mish()
        
        # Layer 2 (Residual)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.t_proj2 = nn.Linear(time_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.act2 = nn.Mish()
        
        # Layer 3 (Residual)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.t_proj3 = nn.Linear(time_dim, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.act3 = nn.Mish()
        
        # Output Noise Prediction Layer
        self.fc_out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Predicts noise epsilon_theta(x_t, t).
        """
        t_emb = self.time_mlp(t.float())
        
        h = self.fc1(x) + self.t_proj1(t_emb)
        h = self.act1(self.bn1(h))
        
        h_res = h
        h = self.fc2(h) + self.t_proj2(t_emb)
        h = self.act2(self.bn2(h)) + h_res
        
        h_res = h
        h = self.fc3(h) + self.t_proj3(t_emb)
        h = self.act3(self.bn3(h)) + h_res
        
        out = self.fc_out(h)
        return out
