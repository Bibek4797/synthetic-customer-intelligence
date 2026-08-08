# Mathematical Implementation Audit — VAE, CTGAN, and Diffusion

This document performs a line-by-line mathematical audit of the custom PyTorch implementations for **Variational Autoencoder (VAE)**, **Conditional Tabular GAN (CTGAN)**, and **Tabular Denoising Diffusion Probabilistic Model (DDPM)**.

---

## 1. Variational Autoencoder (VAE) Mathematical Audit

### Equation 1.1: Reparameterization Trick
$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

- **Code Location**: `src/models/vae/model.py`, lines 96–100:
  ```python
  if self.training:
      std = torch.exp(0.5 * logvar)
      eps = torch.randn_like(std)
      return mu + eps * std
  return mu
  ```
- **Term Explanation**:
  - `mu`: Estimated latent mean $\boldsymbol{\mu}(\mathbf{x})$.
  - `logvar`: Estimated latent log-variance $\log\boldsymbol{\sigma}^2$.
  - `std`: Latent standard deviation $\boldsymbol{\sigma} = \exp\left(\frac{1}{2} \log\boldsymbol{\sigma}^2\right)$.
  - `eps`: Standard normal noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Correct implementation. Stochastically isolates random sampling during training and returns deterministic mean $\boldsymbol{\mu}$ during evaluation.

---

### Equation 1.2: Kullback-Leibler (KL) Divergence
$$D_{\text{KL}}\left(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right) = -\frac{1}{2} \sum_{j=1}^{d_z} \left(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\right)$$

- **Code Location**: `src/models/vae/model.py`, line 141:
  ```python
  kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
  ```
- **Term Explanation**:
  - `logvar`: $\log(\sigma_j^2)$.
  - `mu.pow(2)`: $\mu_j^2$.
  - `logvar.exp()`: $\exp(\log\sigma_j^2) = \sigma_j^2$.
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Correct closed-form Gaussian KL divergence computation.

---

### Equation 1.3: Evidence Lower Bound (ELBO) Loss
$$\mathcal{L}_{\text{ELBO}}(\phi, \theta) = \mathcal{L}_{\text{MSE}}(\mathbf{x}_{\text{num}}, \hat{\mathbf{x}}_{\text{num}}) + \sum_k \text{CE}(\mathbf{x}_{\text{cat}, k}, \hat{\mathbf{x}}_{\text{cat}, k}) + \beta \cdot D_{\text{KL}}$$

- **Code Location**: `src/models/vae/model.py`, lines 127–143 & `train.py`, line 169:
  ```python
  loss_num = F.mse_loss(recon_num, x_num_true, reduction="sum")
  loss_cat += F.cross_entropy(logits, target, reduction="sum")
  total_loss = recon_loss + beta * kl_loss
  ```
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Correct multi-head continuous (MSE) + categorical (CCE) loss sum with KL annealing factor $\beta$.

---

## 2. Conditional Tabular GAN (CTGAN) Mathematical Audit

### Equation 2.1: Wasserstein GAN with Gradient Penalty (WGAN-GP) Loss
$$\mathcal{L}_D = -\mathbb{E}_{\mathbf{x} \sim P_{\text{real}}}[D(\mathbf{x}, \mathbf{c})] + \mathbb{E}_{\hat{\mathbf{x}} \sim P_{\text{syn}}}[D(\hat{\mathbf{x}}, \mathbf{c})] + \lambda_{\text{GP}} \mathbb{E}_{\tilde{\mathbf{x}}}\left[\left(\|\nabla_{\tilde{\mathbf{x}}} D(\tilde{\mathbf{x}}, \mathbf{c})\|_2 - 1\right)^2\right]$$

- **Code Location**: `src/models/gan/train.py`, lines 85–106 & line 193:
  ```python
  alpha = torch.rand(batch_size, 1, device=device)
  interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
  d_interpolates = critic(interpolates, cond_samples)
  gradients = autograd.grad(outputs=d_interpolates, inputs=interpolates, ...)[0]
  gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
  c_loss = c_fake.mean() - c_real.mean() + lambda_gp * gp
  ```
- **Term Explanation**:
  - `c_real.mean()`: $\mathbb{E}_{\mathbf{x}}[D(\mathbf{x}, \mathbf{c})]$.
  - `c_fake.mean()`: $\mathbb{E}_{\hat{\mathbf{x}}}[D(\hat{\mathbf{x}}, \mathbf{c})]$.
  - `gp`: Penalty enforcing 1-Lipschitz condition ($\|D\|_L \le 1$).
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Mathematically sound WGAN-GP loss implementation.

---

### Equation 2.2: Mode-Specific Normalization (VGM Scalar Offset)
$$\alpha_{i, j} = \frac{x_{i, j} - \mu_{k^*}}{4 \sigma_{k^*}}$$

- **Code Location**: `src/models/gan/data_transformer.py`, lines 65–70:
  ```python
  offset = (val - mean) / (4 * std)
  ```
- **Term Explanation**:
  - `val`: Continuous feature scalar value $x_{i, j}$.
  - `mean`, `std`: Mean $\mu_{k^*}$ and standard deviation $\sigma_{k^*}$ of assigned Gaussian mixture component $k^*$.
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Bounds continuous offsets safely within $[-0.99, 0.99]$.

---

## 3. Tabular Denoising Diffusion Probabilistic Model (DDPM) Audit

### Equation 3.1: Closed-Form Forward Noise Addition
$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

- **Code Location**: `src/models/diffusion/train.py`, lines 61–68:
  ```python
  sqrt_alphas_cumprod_t = torch.tensor(self.sqrt_alphas_cumprod[t.cpu().numpy()], ...).unsqueeze(1)
  sqrt_one_minus_alphas_cumprod_t = torch.tensor(self.sqrt_one_minus_alphas_cumprod[t.cpu().numpy()], ...).unsqueeze(1)
  x_noisy = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
  ```
- **Term Explanation**:
  - `sqrt_alphas_cumprod`: $\sqrt{\bar{\alpha}_t}$.
  - `sqrt_one_minus_alphas_cumprod`: $\sqrt{1 - \bar{\alpha}_t}$.
  - `noise`: Injected Gaussian noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Correct implementation of DDPM closed-form noisy sample generation.

---

### Equation 3.2: Reverse Denoising Sampling Posterior Mean
$$\boldsymbol{\mu}_{\theta}(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}} \left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\right)$$

- **Code Location**: `src/models/diffusion/generate.py`, line 84:
  ```python
  mu_t = (1.0 / sqrt_alpha_t) * (x_t - (beta_t / sqrt_one_minus_alpha_bar_t) * noise_pred)
  ```
- **Term Explanation**:
  - `sqrt_alpha_t`: $\sqrt{\alpha_t} = \sqrt{1 - \beta_t}$.
  - `noise_pred`: Predicted noise vector $\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)$.
- **Match Status**: **EXACT MATCH**.
- **Audit Findings**: Correct reverse DDPM posterior mean equation.

---

## 4. Overall Audit Summary

| Model | Evaluated Equations | Implementation Match | Code Bugs Found | Methodological Warnings |
|---|---|---|---|---|
| **VAE** | Reparameterization, KL Divergence, Multi-head ELBO | **100% Match** | None | Continuous mode-smoothing inherent to Gaussian VAEs |
| **CTGAN** | WGAN-GP Loss, Gradient Penalty, VGM Offset | **100% Match** | None | Minor structural condition leakage without hard masking |
| **Diffusion** | Forward Noise Addition, Reverse Posterior Mean | **100% Match** | None (`import math` fixed in Phase 7) | $\mathcal{O}(T)$ reverse sampling latency |
