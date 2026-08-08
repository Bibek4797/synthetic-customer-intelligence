"""
src/models/gan/model.py
-----------------------
PyTorch Generator and Discriminator (Critic) Architectures for CTGAN.

Features:
- Residual Multi-Layer Perceptron (ResidualFC) blocks for stable gradient flow.
- Generator maps noise z + condition vector c to mixed tabular representations (alpha, beta, cat_logits).
- Discriminator (Critic) maps tabular features x + condition vector c to unbounded scalar score D(x, c)
  evaluated under Wasserstein GAN with Gradient Penalty (WGAN-GP).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualFC(nn.Module):
    """Residual Fully-Connected Block with BatchNorm and Dropout."""
    def __init__(self, in_features: int, out_features: int):
        super(ResidualFC, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn(self.fc(x)))
        h = self.drop(h)
        return x + h if x.size(1) == h.size(1) else h


class TabularGenerator(nn.Module):
    def __init__(self, embedding_dim: int, cond_dim: int, output_dim: int,
                 hidden_dim: int = 256, output_info: list = []):
        """
        Parameters:
        -----------
        embedding_dim : int
            Latent noise dimension dz.
        cond_dim : int
            Condition vector dimension dc.
        output_dim : int
            Transformed feature dimension (sum of alpha + beta + cat_ohe).
        hidden_dim : int
            Hidden layer dimension.
        output_info : list
            Slice specifications for continuous and categorical features.
        """
        super(TabularGenerator, self).__init__()
        self.input_dim = embedding_dim + cond_dim
        self.output_info = output_info
        
        self.fc1 = nn.Linear(self.input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.res1 = ResidualFC(hidden_dim, hidden_dim)
        self.res2 = ResidualFC(hidden_dim, hidden_dim)
        
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        input_tensor = torch.cat([z, c], dim=1)
        h = F.relu(self.bn1(self.fc1(input_tensor)))
        h = self.res1(h)
        h = self.res2(h)
        raw_out = self.fc_out(h)
        
        # Apply output activations per slice (Tanh for alpha, Softmax/Gumbel for beta & categories)
        output_slices = []
        curr_idx = 0
        
        for item in self.output_info:
            if item[0] == "continuous":
                alpha_dim = item[1]  # 1
                beta_dim = item[2]   # num_modes
                
                # alpha continuous offset -> Tanh [-1, 1]
                alpha = torch.tanh(raw_out[:, curr_idx: curr_idx + alpha_dim])
                curr_idx += alpha_dim
                
                # beta mode probabilities -> Softmax
                beta = F.softmax(raw_out[:, curr_idx: curr_idx + beta_dim], dim=1)
                curr_idx += beta_dim
                
                output_slices.append(alpha)
                output_slices.append(beta)
            else:
                cat_dim = item[1]
                cat_logits = F.softmax(raw_out[:, curr_idx: curr_idx + cat_dim], dim=1)
                curr_idx += cat_dim
                output_slices.append(cat_logits)
                
        return torch.cat(output_slices, dim=1)


class TabularDiscriminator(nn.Module):
    def __init__(self, input_dim: int, cond_dim: int, hidden_dim: int = 256):
        """
        Critic Network evaluating WGAN-GP score D(x, c).
        """
        super(TabularDiscriminator, self).__init__()
        self.total_input_dim = input_dim + cond_dim
        
        self.net = nn.Sequential(
            nn.Linear(self.total_input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        input_tensor = torch.cat([x, c], dim=1)
        return self.net(input_tensor)
