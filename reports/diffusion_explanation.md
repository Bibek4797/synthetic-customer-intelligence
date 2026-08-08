# Tabular Diffusion (DDPM) Model for Synthetic Customer Data — Technical & Conceptual Report

This report documents **Phase 6: Denoising Diffusion Probabilistic Model (DDPM) Implementation** for the **Synthetic Customer Intelligence Platform**. We explain the mathematical formulation, noise scheduling, sinusoidal time embeddings, reverse ancestral sampling, and present a conceptual comparison matrix (**VAE vs. GAN/CTGAN vs. Diffusion**).

---

## 1. Mathematical Formulation & Core Concepts

---

### 1.1 Forward Diffusion Process: $q(\mathbf{x}_1, \dots, \mathbf{x}_T \mid \mathbf{x}_0)$
The forward diffusion process progressively adds small Gaussian noise to an input vector $\mathbf{x}_0$ over $T = 1,000$ discrete time steps according to a fixed linear variance schedule $\beta_1, \dots, \beta_T$ ($\beta_t \in [10^{-4}, 0.02]$):
$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\left(\mathbf{x}_t; \sqrt{1 - \beta_t} \mathbf{x}_{t-1}, \beta_t \mathbf{I}\right)$$

Using the properties of Gaussian distributions, we can sample noisy vector $\mathbf{x}_t$ directly at any arbitrary step $t$ without iterating through intermediate steps:
$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
where $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$.

---

### 1.2 Denoising Network: $\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)$
The denoising network is a deep Residual MLP $\boldsymbol{\epsilon}_{\theta}$ that takes noisy state $\mathbf{x}_t$ and a sinusoidal time embedding $\mathbf{t}_{\text{emb}}$ to predict the exact Gaussian noise $\boldsymbol{\epsilon}$ added at step $t$.

---

### 1.3 Objective Function (Noise Prediction MSE)
Following Ho et al. (2020), the neural network minimizes the simplified mean squared error (MSE) loss:
$$\mathcal{L}(\theta) = \mathbb{E}_{t \sim U(1, T), \mathbf{x}_0, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}\left[\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\right\|^2\right]$$

---

### 1.4 Reverse Ancestral Sampling Algorithm ($T \to 0$)
To generate a new synthetic customer profile:
1. Draw pure noise $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$.
2. For $t = T, T-1, \dots, 1$:
   a. Predict noise $\hat{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)$.
   b. Compute posterior mean:
      $$\boldsymbol{\mu}_{\theta}(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}} \left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \hat{\boldsymbol{\epsilon}}\right)$$
   c. Sample $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ if $t > 1$ else $\mathbf{z} = \mathbf{0}$:
      $$\mathbf{x}_{t-1} = \boldsymbol{\mu}_{\theta}(\mathbf{x}_t, t) + \sqrt{\sigma_t^2} \mathbf{z}, \quad \text{where } \sigma_t^2 = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t$$
3. Resulting vector $\mathbf{x}_0$ is passed to `inverse_transform` for continuous columns and `argmax` for categorical slices.

---

## 2. Why Diffusion Models are Powerful for Tabular Data

1. **Non-Adversarial Training Stability**: Unlike GANs, which suffer from mode collapse and oscillatory Generator/Discriminator dynamics, diffusion models optimize a stable, convex MSE loss. Training is completely stable and predictable.
2. **Superior Mode Coverage & Density Estimation**: By breaking generation into 1,000 fine-grained reverse denoising steps, diffusion models naturally learn multi-modal distribution densities (e.g. bi-modal `tenure` distributions) without mode collapse.
3. **Flexible Representation**: Mixed continuous/categorical features scaled to $[-1, 1]$ are gradually denoised from pure noise, preserving subtle continuous-discrete correlation dependencies.

---

## 3. Conceptual Model Comparison Matrix: VAE vs. GAN/CTGAN vs. Diffusion

| Dimension / Property | Variational Autoencoder (VAE) | Conditional GAN (CTGAN) | Tabular Diffusion (DDPM) |
|---|---|---|---|
| **Underlying Mechanism** | Probabilistic latent space mapping via ELBO maximisation | Minimax zero-sum adversarial game between Generator & Critic | Iterative stochastic forward noise addition & reverse denoising |
| **Training Objective** | $\mathcal{L}_{\text{Recon}} + \beta \cdot D_{\text{KL}}(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | WGAN-GP: Wasserstein distance + Gradient Penalty ($\lambda=10$) | Denoising MSE loss $\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\|^2$ |
| **Training Stability** | Highly stable (Analytic ELBO loss) | Unstable / Hyperparameter sensitive (Adversarial balance required) | Extremely stable (Supervised MSE noise prediction) |
| **Mode Collapse Risk** | Low (KL divergence forces latent coverage) | High risk in standard GANs; mitigated by CTGAN's VGM & training-by-sampling | Minimal (Iterative score-matching covers full distribution manifold) |
| **Sampling Speed** | Fast (Single decoder forward pass: $\mathcal{O}(1)$) | Fast (Single generator forward pass: $\mathcal{O}(1)$) | Slow (Requires $T=1,000$ sequential reverse passes) |
| **Handling Non-Gaussian Multimodal Data** | Tends to smooth out sharp multi-modal peaks (MSE mode-blurring) | Mode-Specific Normalization (VGM 10 modes) handles bi-modal peaks well | Iterative denoising naturally reconstructs multi-modal peaks |
| **Discrete Categorical Handling** | Multi-head Softmax outputs + Cross Entropy | Gumbel-Softmax / Softmax outputs + Conditional Sampling | One-Hot features scaled to $[-1, 1]$ + final `argmax` step |

---

## 4. Output Verification

- **Output File**: `data/synthetic/diffusion_synthetic.csv`
- **Output Dimensions**: **7,043 rows $\times$ 20 columns** (matching real dataset schema).
- **Missing Values**: **0**.
- **Downstream Note**: Complete comparative evaluation across all 3 generative paradigms (VAE vs. CTGAN vs. Diffusion) regarding marginal similarity, correlation fidelity, downstream predictive utility ($TSTR$), customer cluster preservation, and privacy memorization will be conducted in Phase 7.
