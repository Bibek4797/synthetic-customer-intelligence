# Variational Autoencoder (VAE) for Synthetic Customer Data — Technical & Mathematical Report

This report documents **Phase 4: Variational Autoencoder (VAE) Implementation** for the **Synthetic Customer Intelligence Platform**. We explain the mathematical formulation, mixed tabular network architecture, training dynamics, sampling process, and theoretical limitations of VAEs when applied to tabular customer data.

---

## 1. Mathematical Formulation

A **Variational Autoencoder (VAE)** is a probabilistic generative model that learns a continuous latent variable space $\mathbf{z} \in \mathbb{R}^{d_z}$ to model an underlying data distribution $p(\mathbf{x})$.

---

### 1.1 Encoder Network: $q_{\phi}(\mathbf{z} \mid \mathbf{x})$
The encoder network parameterizes a variational approximation $q_{\phi}(\mathbf{z} \mid \mathbf{x})$ of the true intractable posterior $p(\mathbf{z} \mid \mathbf{x})$. For an input vector $\mathbf{x} \in \mathbb{R}^d$, the encoder outputs the parameters of a multivariate Gaussian with diagonal covariance:
$$q_{\phi}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}\left(\mathbf{z}; \boldsymbol{\mu}_{\phi}(\mathbf{x}), \operatorname{diag}(\boldsymbol{\sigma}_{\phi}^2(\mathbf{x}))\right)$$

To ensure numerical stability during optimization, the neural network outputs log-variance rather than variance directly:
$$\boldsymbol{\mu} = \text{Linear}_{\mu}(h_{\text{enc}}), \quad \log(\boldsymbol{\sigma}^2) = \text{Linear}_{\text{logvar}}(h_{\text{enc}})$$

---

### 1.2 Latent Representation: $\mathbf{z}$
The latent space $\mathbf{z} \in \mathbb{R}^{d_z}$ ($d_z = 16$ in our setup) is a lower-dimensional continuous manifold that captures the essential non-linear structure, correlation dependencies, and semantic factors of customer behavior.

---

### 1.3 Reparameterization Trick
Drawing samples $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ directly involves a non-differentiable stochastic sampling step that blocks standard backpropagation gradient flow $\nabla_{\phi} \mathcal{L}$.

We solve this using the **Reparameterization Trick**:
$$\mathbf{z} = \boldsymbol{\mu}(\mathbf{x}) + \boldsymbol{\sigma}(\mathbf{x}) \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$$
where $\odot$ denotes element-wise Hadamard multiplication. By isolating the stochasticity into an external parameterless random draw $\boldsymbol{\epsilon}$, the latent vector $\mathbf{z}$ becomes a deterministic, differentiable function of $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$, enabling backpropagation via $\frac{\partial \mathbf{z}}{\partial \boldsymbol{\mu}} = 1$ and $\frac{\partial \mathbf{z}}{\partial \boldsymbol{\sigma}} = \boldsymbol{\epsilon}$.

---

### 1.4 Decoder Network: $p_{\theta}(\mathbf{x} \mid \mathbf{z})$
The decoder maps a latent vector $\mathbf{z}$ back to feature reconstruction predictions $\hat{\mathbf{x}} \sim p_{\theta}(\mathbf{x} \mid \mathbf{z})$.

---

### 1.5 Mixed-Type Reconstruction Loss ($\mathcal{L}_{\text{Recon}}$)
Tabular data contains mixed continuous and multi-categorical features. Treating all features as continuous Gaussians leads to severe mode-blending bugs. We construct specialized multi-head decoder outputs:

1. **Continuous Features** ($\mathbf{x}_{\text{num}} \in [0, 1]^3$: `tenure`, `MonthlyCharges`, `TotalCharges`):
   $$\mathcal{L}_{\text{MSE}} = \sum_{i=1}^{3} (x_{i} - \hat{x}_{i})^2$$
2. **Categorical Features** ($K = 16$ nominal features):
   For each categorical variable $k$ with cardinality $c_k$, the decoder outputs logits $\mathbf{o}_k \in \mathbb{R}^{c_k}$. The loss is evaluated using Categorical Cross-Entropy (CCE):
   $$\mathcal{L}_{\text{CCE}, k} = -\sum_{c=1}^{c_k} y_{k, c} \log \left(\frac{\exp(o_{k, c})}{\sum_{m=1}^{c_k} \exp(o_{k, m})}\right)$$
3. **Total Reconstruction Loss**:
   $$\mathcal{L}_{\text{Recon}} = \mathcal{L}_{\text{MSE}} + \sum_{k=1}^{K} \mathcal{L}_{\text{CCE}, k}$$

---

### 1.6 Kullback-Leibler (KL) Divergence
The KL divergence measures how much the learned posterior distribution $q_{\phi}(\mathbf{z} \mid \mathbf{x})$ deviates from the prior distribution $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$:
$$D_{\text{KL}}\left(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right) = \int q_{\phi}(\mathbf{z} \mid \mathbf{x}) \log \frac{q_{\phi}(\mathbf{z} \mid \mathbf{x})}{p(\mathbf{z})} d\mathbf{z}$$

For two diagonal Gaussians, this yields an exact closed-form analytical expression:
$$\mathcal{L}_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^{d_z} \left(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\right)$$

---

### 1.7 Evidence Lower Bound (ELBO)
The objective function of a VAE maximizes the ELBO:
$$\mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_{\phi}(\mathbf{z} \mid \mathbf{x})}[\log p_{\theta}(\mathbf{x} \mid \mathbf{z})] - D_{\text{KL}}\left(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z})\right)$$

In PyTorch, we minimize the negative ELBO loss:
$$\mathcal{L}_{\text{Total}} = \mathcal{L}_{\text{Recon}} + \beta \cdot \mathcal{L}_{\text{KL}}$$
where $\beta \in [0, 1]$ is a KL-annealing scaling hyperparameter.

---

### 1.8 Why the KL Term is Necessary
Without the KL divergence term ($\beta = 0$), the VAE reduces to a standard deterministic Autoencoder. The encoder will assign widely separated point embeddings to individual training instances (memorization), leaving unmapped empty voids throughout latent space. When sampling random noise $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ during generation, the decoder would land in empty regions and produce corrupted synthetic rows.

The KL term forces the encoder to pack all latent distributions $q_{\phi}(\mathbf{z} \mid \mathbf{x})$ tightly around the standard normal prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ without gaps, guaranteeing that any sample $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ decodes into a realistic customer profile.

---

## 2. PyTorch Architecture & Implementation Details

```
Input Vector x (Length: 3 Continuous + 36 One-Hot Categories = 39)
         │
         ▼
┌──────────────────────────────────────┐
│ ENCODER MLP                          │
│ Dense(39 -> 128) + BatchNorm + Leaky │
│ Dense(128 -> 64) + BatchNorm + Leaky │
└──────────────────┬───────────────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
    fc_mu (64 -> 16)   fc_logvar (64 -> 16)
         │                   │
         └─────────┬─────────┘
                   ▼
  Reparameterization: z = mu + exp(0.5*logvar) * eps
                   │
                   ▼
┌──────────────────────────────────────┐
│ DECODER MLP                          │
│ Dense(16 -> 64) + BatchNorm + Leaky  │
│ Dense(64 -> 128) + BatchNorm + Leaky │
└──────────────────┬───────────────────┘
                   │
   ┌───────────────┴───────────────┐
   ▼                               ▼
head_num (128 -> 3)          heads_cat (16 heads)
[Sigmoid -> MSE]             [Linear -> Softmax CCE]
```

- **Encoder**: 2 hidden layers ($128 \to 64$) with `BatchNorm1d`, `LeakyReLU(0.2)`, and `Dropout(0.1)`.
- **Latent Dimension**: $d_z = 16$.
- **Decoder**: 2 hidden layers ($64 \to 128$).
- **Output Heads**:
  - `head_num`: Sigmoid output for 3 continuous columns (`tenure`, `MonthlyCharges`, `TotalCharges`).
  - `heads_cat`: 16 independent Linear heads emitting logits for each categorical column.
- **Optimizer**: Adam ($\text{lr} = 10^{-3}$, weight decay $= 10^{-5}$).
- **KL Annealing**: $\beta$ warms up linearly from $0.0$ to $1.0$ over epochs $1 \dots 30$.

---

## 3. Synthetic Data Sampling & Inverse Transformations (`generate.py`)

To generate synthetic data post-training:
1. Sample $N = 7,043$ latent vectors $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{16})$.
2. Pass $\mathbf{z}$ through `model.decode(z)` to obtain continuous predictions $\hat{\mathbf{x}}_{\text{num}}$ and categorical logits $\mathbf{o}_k$.
3. **Continuous Reconstruction**: Apply `MinMaxScaler.inverse_transform()` on $\hat{\mathbf{x}}_{\text{num}}$.
4. **Categorical Reconstruction**: Compute $\text{argmax}_c (o_{k, c})$ per head to extract predicted class indices, then apply `LabelEncoder.inverse_transform()`.
5. Save final table to `data/synthetic/vae_synthetic.csv`.

---

## 4. Theoretical Limitations of VAEs on Tabular Data

While VAEs provide clean probabilistic sampling, they exhibit several fundamental limitations when applied to tabular datasets:

1. **Continuous Latent Space Assumption**: Standard VAEs assume a continuous unimodal Gaussian prior $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$. Real tabular features (like bi-modal `tenure` or discrete categorical combinations) often lie on disjoint manifold clusters rather than a smooth continuous Gaussian blob.
2. **Mode Smoothing / Blurring**: The MSE reconstruction loss on continuous variables tends to average out distinct modes, producing smoothed synthetic values near distribution means instead of sharp peaks (e.g. smoothing the spikes at month 1 and month 72 into mid-range tenures).
3. **Hard Discrete Constraint Violations**: VAEs decode continuous logits independently. They do not naturally enforce hard conditional rules (e.g., `InternetService == "No"` requiring `"No internet service"` across add-ons) unless explicitly conditioned or loss-reweighted.

---

## 5. Output Verification

- **Output File**: `data/synthetic/vae_synthetic.csv`
- **Output Dimensions**: **7,043 rows $\times$ 20 columns** (matching real dataset schema).
- **Missing Values**: **0**.
- **Downstream Note**: At this stage, synthetic data has only been generated. Formal statistical fidelity, downstream predictive utility ($TSTR$), and privacy/memorization checks will be evaluated in subsequent comparison phases.
