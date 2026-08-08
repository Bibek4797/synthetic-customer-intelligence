# CTGAN / Conditional GAN for Synthetic Customer Data — Technical & Mathematical Report

This report documents **Phase 5: CTGAN (Conditional Tabular Generative Adversarial Network) Implementation** for the **Synthetic Customer Intelligence Platform**. We explain the mathematical formulation, mixed tabular network architecture, Mode-Specific Normalization (VGM), WGAN-GP loss, Training-by-Sampling, and provide an interview-ready theoretical Q&A section.

---

## 1. Mathematical Foundations & Core Concepts

---

### 1.1 Generator: $G_{\theta}(\mathbf{z}, \mathbf{c})$
The Generator network $G_{\theta}$ is a parameterized deep neural network that maps a combined latent vector—comprising random Gaussian noise $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ and a conditional vector $\mathbf{c} \in \mathbb{R}^{d_c}$—into synthetic tabular feature representations:
$$\hat{\mathbf{x}} = G_{\theta}(\mathbf{z}, \mathbf{c})$$
In CTGAN, the output vector $\hat{\mathbf{x}}$ comprises continuous scalar offsets $\alpha$, Gaussian mode assignment probabilities $\boldsymbol{\beta}$ (Softmax), and one-hot categorical logits (Softmax).

---

### 1.2 Discriminator (Critic): $D_{\omega}(\mathbf{x}, \mathbf{c})$
Unlike standard GAN discriminators that output probabilities $D(\mathbf{x}) \in [0, 1]$ via Sigmoid, CTGAN uses a **Wasserstein Critic** $D_{\omega}(\mathbf{x}, \mathbf{c}) \in \mathbb{R}$ that outputs an unconstrained real scalar score evaluating the realness of sample $\mathbf{x}$ given condition vector $\mathbf{c}$.

---

### 1.3 Adversarial Training & WGAN-GP Loss
Standard GANs optimize Jensen-Shannon divergence, which suffers from vanishing gradients when real and synthetic distributions have non-overlapping support. CTGAN optimizes the **Earth Mover's (Wasserstein-1) Distance**:
$$W(P_{\text{real}}, P_{\text{syn}}) = \sup_{\|D\|_L \le 1} \mathbb{E}_{\mathbf{x} \sim P_{\text{real}}}[D(\mathbf{x}, \mathbf{c})] - \mathbb{E}_{\hat{\mathbf{x}} \sim P_{\text{syn}}}[D(\hat{\mathbf{x}}, \mathbf{c})]$$

To enforce the 1-Lipschitz condition ($\|D\|_L \le 1$), we use **Wasserstein GAN with Gradient Penalty (WGAN-GP)**:

#### Critic Loss ($\mathcal{L}_D$):
$$\mathcal{L}_D = -\mathbb{E}_{\mathbf{x} \sim P_{\text{real}}}[D(\mathbf{x}, \mathbf{c})] + \mathbb{E}_{\hat{\mathbf{x}} \sim P_{\text{syn}}}[D(\hat{\mathbf{x}}, \mathbf{c})] + \lambda_{\text{GP}} \cdot \mathbb{E}_{\tilde{\mathbf{x}}}\left[\left(\|\nabla_{\tilde{\mathbf{x}}} D(\tilde{\mathbf{x}}, \mathbf{c})\|_2 - 1\right)^2\right]$$
where $\tilde{\mathbf{x}} = \epsilon \mathbf{x} + (1 - \epsilon) \hat{\mathbf{x}}$ with $\epsilon \sim U(0, 1)$ is a convex interpolation between real and synthetic rows, and $\lambda_{\text{GP}} = 10.0$ penalizes gradients deviating from unit norm $1$.

#### Generator Loss ($\mathcal{L}_G$):
$$\mathcal{L}_G = -\mathbb{E}_{\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}[D(G(\mathbf{z}, \mathbf{c}), \mathbf{c})] + \mathcal{L}_{\text{cond}}(\mathbf{c}, \hat{\mathbf{c}})$$
where $\mathcal{L}_{\text{cond}}$ forces the Generator to satisfy the specified condition vector $\mathbf{c}$.

---

### 1.4 Latent Noise: $\mathbf{z}$
Random vector $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64})$ providing stochastic entropy to generate diverse synthetic rows.

---

### 1.5 Conditional Generation ($\mathbf{c}$)
To generate synthetic data matching specific attributes (e.g. `InternetService = "Fiber optic"`), the condition vector $\mathbf{c}$ encodes a binary mask $\mathbf{m}_k$ and a one-hot category selection $\mathbf{d}_k$. Both Generator and Critic receive $\mathbf{c}$ as input.

---

## 2. Why Standard GANs Fail on Tabular Data

Standard Vanilla GANs (e.g., DCGAN) perform exceptionally well on continuous image pixels but fail catastrophically on tabular customer data due to three fundamental obstacles:

1. **Non-Differentiable Categorical Features**: Image pixels are continuous scalars in $[0, 1]$, whereas tabular categories (e.g., `Contract` = Month-to-month) are discrete tokens. Discrete sampling requires an `argmax` operation, which has zero gradient everywhere ($\frac{\partial \operatorname{argmax}}{\partial \theta} = 0$), completely severing backpropagation from Discriminator to Generator.
2. **Multimodal Non-Gaussian Continuous Distributions**: Numerical features like customer `tenure` exhibit complex multi-modal distributions (sharp peaks at month 1 and month 72). Standard GAN generators trained with MSE or standard Gaussian noise suffer from severe **mode collapse**, generating values clustered around a single average mode while ignoring minority modes.
3. **Severe Category Imbalance**: Minor categories (e.g. `SeniorCitizen = 1` or rare payment channels) appear infrequently in standard mini-batches. Discriminators quickly learn to penalize synthetic samples containing minor categories, causing the Generator to drop rare categories entirely.

---

## 3. How CTGAN Overcomes Tabular Obstacles

CTGAN solves all three tabular failure modes through two key innovations:

### 3.1 Mode-Specific Normalization (Variational Gaussian Mixture - VGM)
To handle non-Gaussian multi-modal continuous features (e.g. `tenure`, `MonthlyCharges`, `TotalCharges`):
1. Fit a Variational Gaussian Mixture Model (VGM with 10 modes) to each continuous feature $C_i$.
2. Represent each continuous scalar $x_{i, j}$ as a combined vector $(\alpha_{i, j}, \boldsymbol{\beta}_{i, j})$:
   - $\boldsymbol{\beta}_{i, j} \in \mathbb{R}^{10}$: One-hot vector indicating the assigned Gaussian mode $k^* = \operatorname{argmax}_k P(\text{mode } k \mid x_{i, j})$.
   - $\alpha_{i, j} \in [-0.99, 0.99]$: Normalized scalar offset within mode $k^*$:
     $$\alpha_{i, j} = \frac{x_{i, j} - \mu_{k^*}}{4 \sigma_{k^*}}$$
3. The Generator generates continuous values as differentiable probabilities $\boldsymbol{\beta}$ (Softmax) and continuous offsets $\alpha$ (Tanh), completely eliminating mode collapse!

```
Raw Continuous Scalar x (e.g. tenure = 72)
                   │
                   ▼
       [ VGM GMM 10 Modes ]
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
Scalar Offset alpha    Mode Vector beta
   (e.g., +0.82)      ([0,0,0,0,0,0,0,0,0,1])
```

---

### 3.2 Conditional Generator & Training-by-Sampling
To overcome extreme categorical imbalance:
1. **Conditional Vector $\mathbf{c}$**: One-hot representation of a selected categorical feature $k$ and value $v$.
2. **Training-by-Sampling**: During each training step, categories are sampled inversely proportional to their log frequency, ensuring minor categories are presented to the Generator equally often.
3. **Cross-Entropy Conditional Loss**: Penalizes the Generator if generated category $\hat{\mathbf{x}}_k$ does not match condition $\mathbf{c}$.

---

## 4. Interview-Ready Q&A Section

### Q1: Why use WGAN-GP instead of a standard Minimax GAN for tabular data?
> **Answer**: Standard GANs use binary cross-entropy ($D(\mathbf{x}) \in [0, 1]$), which leads to vanishing gradients when the Discriminator becomes too strong, or mode collapse when the Generator finds a single fake sample that fools the Discriminator. WGAN-GP uses Wasserstein-1 (Earth Mover's) distance with an unconstrained Critic $D(\mathbf{x}) \in \mathbb{R}$ and a Gradient Penalty ($\lambda = 10$). This provides smooth, non-vanishing gradients everywhere, guaranteeing stable convergence even across highly sparse tabular one-hot encodings.

### Q2: How does CTGAN generate discrete categorical variables if argmax is non-differentiable?
> **Answer**: During training, CTGAN's Generator outputs continuous Softmax probabilities over each categorical feature slice rather than discrete tokens. The Discriminator receives these continuous Softmax distributions directly. Because Softmax is fully differentiable ($\frac{\partial \text{Softmax}}{\partial \theta}$ exists everywhere), gradients flow smoothly through the Generator. Discrete `argmax` decoding is applied strictly at inference time during `generate.py`.

### Q3: What is Mode-Specific Normalization (VGM) and why is standard StandardScaler insufficient?
> **Answer**: Standard `StandardScaler` assumes a single unimodal Gaussian distribution $\mathcal{N}(\mu, \sigma^2)$. If a feature like `tenure` is bi-modal (peaks at 1 and 72 months), scaling by $(\mathbf{x} - \mu) / \sigma$ preserves the bi-modality, forcing the Generator to learn complex multi-modal density functions that often collapse. Mode-Specific Normalization fits a Gaussian Mixture Model to decompose the feature into 10 simple unimodal Gaussians, representing the feature as a mode index (one-hot $\boldsymbol{\beta}$) and a bounded offset ($\alpha \in [-1, 1]$). Each offset $\alpha$ is strictly unimodal Gaussian, making it trivial for neural networks to generate accurately.

---

## 5. Output Verification

- **Output File**: `data/synthetic/ctgan_synthetic.csv`
- **Output Dimensions**: **7,043 rows $\times$ 20 columns** (matching real dataset schema).
- **Missing Values**: **0**.
- **Downstream Note**: Detailed comparative metrics (statistical similarity, $TSTR$ predictive utility, privacy memorization) will be conducted in Phase 7.
