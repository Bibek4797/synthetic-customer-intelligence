# Data Science & Machine Learning Interview Core Topics Guide

This guide is designed for **ML/Data Science Placement Portfolio Interviews**. It provides concise, mathematically sound answers to the core technical and business questions an interviewer might ask about the **Synthetic Customer Intelligence Platform**.

---

## Topic A: Synthetic Customer Data Motivation

### Q1: Why do enterprise data science teams need synthetic customer data?
- **Answer**: Real customer data contains sensitive Personal Identifiable Information (PII) subject to GDPR, CCPA, and internal privacy governance. Granting access to real micro-data for model prototyping, software sandboxes, or external vendors takes months of legal approvals. Synthetic data provides privacy-preserving surrogate tables that mimic real population distributions $P(\mathbf{x})$, enabling instant data access.

### Q2: Why not just use traditional anonymization (masking, k-anonymity, or noise addition)?
- **Answer**: Traditional anonymization adds independent noise to individual columns or aggregates rows into coarse $k$-anonymous buckets. This destroys non-linear feature correlations ($TotalCharges \approx tenure \times MonthlyCharges$) and degrades downstream ML utility. Generative models learn joint multivariate density manifolds, preserving feature correlations while generating entirely artificial customer records.

---

## Topic B: Variational Autoencoder (VAE)

### Q1: How does a Tabular VAE work mathematically?
- **Encoder**: Maps input vector $\mathbf{x} \in \mathbb{R}^d$ to mean $\boldsymbol{\mu} \in \mathbb{R}^{16}$ and log-variance $\log\boldsymbol{\sigma}^2 \in \mathbb{R}^{16}$.
- **Reparameterization Trick**: Isolates random sampling to enable backpropagation:
  $$\mathbf{z} = \boldsymbol{\mu}(\mathbf{x}) + \boldsymbol{\sigma}(\mathbf{x}) \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
- **Decoder**: Maps latent vector $\mathbf{z}$ back to reconstructed continuous features $\hat{\mathbf{x}}_{\text{num}}$ (Sigmoid) and categorical logits $\hat{\mathbf{x}}_{\text{cat}}$ (Multi-head Softmax).
- **ELBO Loss**:
  $$\mathcal{L}_{\text{VAE}} = \text{MSE}(\mathbf{x}_{\text{num}}, \hat{\mathbf{x}}_{\text{num}}) + \text{CCE}(\mathbf{x}_{\text{cat}}, \hat{\mathbf{x}}_{\text{cat}}) + \beta \cdot \left[-\frac{1}{2} \sum_{j=1}^{16} (1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2)\right]$$

### Q2: What is posterior collapse and how did you prevent it?
- **Answer**: Posterior collapse occurs when the KL divergence term dominates during early training steps, forcing $\boldsymbol{\mu} \to \mathbf{0}$ and $\boldsymbol{\sigma} \to \mathbf{1}$. The decoder ignores latent vector $\mathbf{z}$ and outputs global feature means. We prevented this using **KL Annealing**, linearly ramping weight $\beta$ from $0 \to 1$ over the first 30 epochs.

---

## Topic C: Conditional Tabular GAN (CTGAN)

### Q1: Why do standard image GANs fail on tabular customer data?
- **Answer**:
  1. **Non-Differentiable Argmax**: Standard GANs output discrete tokens via `argmax`, which has zero gradients ($\frac{\partial \operatorname{argmax}}{\partial \theta} = 0$), breaking backpropagation. CTGAN passes continuous Softmax logit distributions directly to the Critic during training.
  2. **Multimodal Continuous Features**: Numerical features like `tenure` exhibit sharp multi-modal peaks. Standard GANs suffer from mode collapse. CTGAN solves this using **Mode-Specific Normalization (VGM)**, fitting a 10-component Gaussian Mixture Model per continuous feature.
  3. **Category Imbalance**: Rare categories disappear in mini-batches. CTGAN uses **Training-by-Sampling** with a conditional vector $\mathbf{c}$ to sample rare categories equally during training.

### Q2: What is the WGAN-GP loss and why is Gradient Penalty necessary?
- **Answer**: Standard Minimax GANs optimize JS divergence, leading to vanishing gradients. WGAN-GP optimizes Wasserstein-1 distance with an unconstrained Critic $D(\mathbf{x}) \in \mathbb{R}$. The Gradient Penalty $\lambda_{\text{GP}} = 10.0$ forces Critic gradients to have unit norm ($\|\nabla_{\tilde{\mathbf{x}}} D(\tilde{\mathbf{x}})\|_2 = 1$) on interpolated samples $\tilde{\mathbf{x}} = \epsilon \mathbf{x} + (1-\epsilon) \hat{\mathbf{x}}$, guaranteeing 1-Lipschitz continuity and stable training.

---

## Topic D: Tabular Denoising Diffusion Probabilistic Model (DDPM)

### Q1: How does Tabular DDPM generate synthetic customer records?
- **Forward Noise Addition**: Closed-form noisy sample generation at step $t \in [1, 1000]$:
  $$\mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
- **Denoising Neural Network**: A deep Residual MLP $\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)$ with sinusoidal time embeddings trained to minimize MSE noise prediction loss:
  $$\mathcal{L}(\theta) = \mathbb{E}\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\|^2\right]$$
- **Reverse Ancestral Sampling**: Starting from pure Gaussian noise $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, the model steps backward for $T=1000 \dots 1$, predicting and subtracting noise to recover clean continuous-discrete features $\mathbf{x}_0$.

---

## Topic E: Synthetic Data Statistical Evaluation

### Q1: How did you evaluate marginal distribution similarity?
- **Kolmogorov-Smirnov (KS) Test**: Measures maximum distance $D_{\text{KS}}$ between real and synthetic continuous cumulative distribution functions (CDFs).
- **1D Wasserstein Distance ($W_1$)**: Measures the minimum physical effort required to transform the synthetic continuous distribution into the real distribution.
- **Categorical TVD**: Total Variation Distance $\text{TVD} = \frac{1}{2} \sum |P(x) - Q(x)|$ comparing real vs synthetic categorical level proportions.

### Q2: How did you evaluate correlation preservation?
- **Answer**: Computed Pearson correlation ($r$), Spearman rank correlation ($\rho$), and Cramér's V categorical association matrices ($V$) for both real and synthetic datasets. Evaluated matrix similarity using Mean Absolute Error ($L_1$ MAE) and Frobenius matrix norm distance. Diffusion achieved the lowest Pearson correlation MAE (**0.0225**).

---

## Topic F: Downstream Predictive Utility ($TRTR$ vs $TSTR$)

### Q1: What is the difference between $TRTR$ and $TSTR$?
- **$TRTR$ (Train on Real, Test on Real)**: Upper baseline reference ($n_{\text{train}}=5,634$, $n_{\text{test}}=1,409$).
- **$TSTR$ (Train on Synthetic, Test on Real)**: Downstream classifiers (Random Forest, Logistic Regression) are trained strictly on synthetic data and evaluated on the held-out real test set ($n=1,409$).

### Q2: What were your empirical downstream results?
- **Predictive Retention**: Diffusion $TSTR$ Logistic Regression achieved a Test ROC-AUC of **0.8362** (compared to 0.8417 for Real $TRTR$), proving synthetic data retains strong predictive manifolds.
- **Data Augmentation**: Augmenting real training data with Diffusion synthetic samples boosted downstream HistGradientBoosting churner **Recall from 75.40% to 81.55%** ($+6.15\%$) and increased Test ROC-AUC from **0.8318 to 0.8434**.

---

## Topic G: Customer Segmentation Consistency

### Q1: How did you evaluate customer segment preservation?
- **Answer**: Applied StandardScaler + OneHotEncoder + 14-component PCA (91.37% variance) + $k=4$ KMeans clustering independently to Real, VAE, CTGAN, and Diffusion datasets. Because cluster labels are permutation-invariant, we matched clusters across datasets based on 4 core business personas:
  1. **High-Risk Digital Churners** (~56% churn rate, Fiber optic, Month-to-month).
  2. **Budget Voice Retained** (~7% churn rate, No internet, low charges).
  3. **Mid-Tier Transition** (~26% churn rate, DSL, moderate tenure).
  4. **High-Value Enterprise Loyalists** (~14% churn rate, Two-year contract, high tenure).
- **Finding**: CTGAN achieved a Silhouette score of **0.2483**, matching Real data (**0.2514**) almost perfectly.

---

## Topic H: Privacy & Memorization Analysis

### Q1: Does your synthetic data memorize training records?
- **Answer**: No. We evaluated Distance to Closest Record (DCR) in normalized feature space:
  - **Zero Exact Duplicates**: $0$ exact duplicate rows generated across all models.
  - **Near-Duplicates ($DCR < 0.01$)**: $3$ rows ($0.04\%$) for VAE, $8$ rows ($0.11\%$) for Diffusion, $23$ rows ($0.33\%$) for CTGAN.
  - **Median DCR**: Exceeded **1.01** across all models, matching the reference baseline test-set distance ($1.0001$).

### Q2: Did you evaluate Membership Inference Attacks (MIA)?
- **Answer**: Yes. Evaluated whether $DCR(\mathbf{x}_{\text{train}} \to \text{Syn}) < DCR(\mathbf{x}_{\text{test}} \to \text{Syn})$. All 3 models achieved MIA ROC-AUC scores of $\approx 0.49$, proving that training customer records are no closer to synthetic data than unseen test records.

### Q3: Do you claim formal Differential Privacy ($\epsilon, \delta$-DP)?
- **Answer**: **No.** Empirical privacy diagnostics prove that training set memorization did not occur for this specific dataset, but do not provide mathematical Differential Privacy bounds because DP-SGD gradient noise was not applied during training.

---

## Topic I: Business Interpretation & Deployment Trade-Offs

### Q1: Which model should an enterprise deploy?
- **Offline Data Augmentation**: **Tabular Diffusion (DDPM)** — Best correlation preservation ($MAE=0.0225$), highest $TSTR$ ROC-AUC ($0.8362$), $+6.15\%$ churner recall boost.
- **Customer Segmentation**: **CTGAN** — Preserves sharp multi-modal cluster boundaries ($0.2483$ Silhouette score vs Real $0.2514$).
- **Low-Latency APIs**: **VAE** — Ultra-fast single-pass sampling ($1.2$ s per $7,000$ rows) and highest domain constraint pass rate ($94.29\%$).
