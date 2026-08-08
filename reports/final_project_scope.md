# Final Project Scope & Architecture Reference

This document presents the final, streamlined scope of the **Synthetic Customer Intelligence Platform**.

---

## 1. Project Objective & Central Research Question

> **"Can generative models (VAE, CTGAN, Diffusion) generate synthetic customer data that preserves important statistical structure and remains useful for downstream customer analytics without compromising privacy?"**

The objective is to evaluate whether deep generative architectures can generate realistic, privacy-preserving tabular customer data for enterprise machine learning sandboxes and data-sharing workflows.

---

## 2. Business Motivation

Enterprise customer analytics teams face strict privacy regulations (GDPR, CCPA) and internal governance policies that restrict access to sensitive customer data. Masking or adding independent column noise often destroys non-linear feature relationships ($TotalCharges \approx tenure \times MonthlyCharges$). Generative models learn joint multivariate densities $P(\mathbf{x})$, enabling the creation of realistic synthetic tables for rapid model prototyping and third-party collaboration.

---

## 3. Dataset

- **Dataset**: IBM Telco Customer Churn
- **Dimensions**: $7,043$ rows $\times 20$ columns ($3$ continuous numerical features: `tenure`, `MonthlyCharges`, `TotalCharges`; $16$ categorical features; $1$ binary target: `Churn`).
- **Target Imbalance**: 26.54% churn rate ($1,869$ churners, $5,174$ retained subscribers).
- **Processing**: Standardized split into Real Train ($n=5,634$, 80%) and Real Held-out Test ($n=1,409$, 20%).

---

## 4. Overall Methodology

1. **Ingestion & Baseline**: Establish clean schema and train baseline machine learning classifiers ($TRTR$) on real training data.
2. **Generative Modeling**: Train three distinct generative architectures (VAE, CTGAN, Tabular DDPM) on real training data.
3. **Statistical Fidelity**: Evaluate synthetic continuous distributions, category proportions, and correlation matrices.
4. **Downstream Utility**: Train classifiers on synthetic data ($TSTR$) and augmented data ($TRTS$), evaluating performance on the **exact same untouched real test set** ($n=1,409$).
5. **Customer Segmentation**: Run unsupervised $k=4$ KMeans clustering to verify persona preservation.
6. **Privacy Risk Diagnostics**: Compute nearest-neighbor distances (DCR) and duplicate counts.

---

## 5. Variational Autoencoder (VAE)

- **Architecture**: PyTorch `TabularVAE` mapping inputs $\mathbf{x} \in \mathbb{R}^d$ to a 16-dimensional continuous latent space $(\boldsymbol{\mu}, \log\boldsymbol{\sigma}^2)$.
- **Reparameterization Trick**: $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$, where $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
- **Decoder & Loss**: Sigmoid head for continuous features, 16 Softmax heads for categoricals. Trained via ELBO loss with KL annealing ($\beta = 0 \to 1$ over 30 epochs):
  $$\mathcal{L}_{\text{ELBO}} = \text{MSE}(\mathbf{x}_{\text{num}}, \hat{\mathbf{x}}_{\text{num}}) + \sum_k \text{CCE}(\mathbf{x}_{\text{cat}, k}, \hat{\mathbf{x}}_{\text{cat}, k}) + \beta \cdot D_{\text{KL}}(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I}))$$

---

## 6. Conditional Tabular GAN (CTGAN)

- **Mode-Specific Normalization (VGM)**: Fits a 10-mode Variational Gaussian Mixture model per continuous feature to handle non-Gaussian multimodal distributions.
- **Conditional Generator**: Uses a condition vector $\mathbf{c}$ trained via **Training-by-Sampling** to ensure rare categories are sampled equally.
- **WGAN-GP Critic**: Unconstrained Critic optimizing Wasserstein-1 distance with Gradient Penalty ($\lambda_{\text{GP}} = 10.0$).

---

## 7. Tabular Denoising Diffusion Probabilistic Model (DDPM)

- **Forward Process**: Adds Gaussian noise over $T=1,000$ steps using a linear beta schedule ($\beta_t \in [10^{-4}, 0.02]$).
- **Denoising Network**: Deep Residual MLP $\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)$ with sinusoidal time embeddings optimizing MSE noise prediction loss:
  $$\mathcal{L}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\|^2\right]$$
- **Reverse Sampling**: Iterative 1,000-step reverse ancestral sampling loop ($T \to 0$).

---

## 8. Synthetic-Data Evaluation

Evaluation is streamlined to four interpretable components:
1. **Continuous Distributions**: Visual KDE overlays, Kolmogorov-Smirnov (KS) statistic, 1D Wasserstein distance ($W_1$).
2. **Categorical Proportions**: Bar charts comparing category frequencies (Total Variation Distance).
3. **Feature Relationships**: Pearson correlation matrix visual comparison & pairwise absolute MAE ($L_1$).
4. **Data Validity**: Range validity, string category level-set checks, and duplicate row detection.

---

## 9. Downstream Predictive Utility

Tested across 28 experiments using 4 downstream classifiers (Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting) evaluated on the untouched real test set ($n=1,409$):
- **$TRTR$ (Real Train $\to$ Real Test)**: Benchmark reference (Random Forest ROC-AUC: **0.8420**).
- **$TSTR$ (Synthetic Train $\to$ Real Test)**: Diffusion achieved best $TSTR$ ROC-AUC (**0.8362**), proving synthetic data retains predictive manifolds.
- **$TRTS$ (Real + Synthetic Augmentation $\to$ Real Test)**: Augmenting real training data with Diffusion samples boosted HistGradientBoosting churner **Recall from 75.40% to 81.55%** ($+6.15\%$).

---

## 10. Customer Segmentation

Evaluated using 14-component PCA (91.37% variance explained) + $k=4$ KMeans clustering fit independently across datasets. Preserved 4 core business personas:
1. **High-Risk Digital Churners** (56% churn rate)
2. **Budget Voice Retained** (7% churn rate)
3. **Mid-Tier Transition** (26% churn rate)
4. **High-Value Enterprise Loyalists** (14% churn rate)

CTGAN achieved a Silhouette score of **0.2483**, matching Real data (**0.2514**) almost perfectly.

---

## 11. Privacy Risk Diagnostics

Evaluated empirical distance metrics from synthetic samples to real training records:
- **Zero Exact Duplicates**: $0$ exact duplicates generated across all models.
- **Near-Duplicates ($DCR < 0.01$)**: VAE = 3 (0.04%), Diffusion = 8 (0.11%), CTGAN = 23 (0.33%).
- **Membership Inference Attack (MIA)**: All models achieved MIA ROC-AUC scores of $\approx 0.49$, proving synthetic samples do not leak training membership.
- **Framing**: Formally stated as **empirical privacy-risk diagnostics**, NOT mathematical Differential Privacy guarantees.

---

## 12. Final Evidence-Based Model Comparison

| Evaluation Dimension | VAE | CTGAN | Diffusion (DDPM) | Best Performing Model |
|---|---|---|---|---|
| **Statistical Fidelity** | Moderate (Continuous smoothing) | Good (VGM mode resolution) | **Excellent** (Lowest KS stat 0.1356 & Wasserstein 120.06) | **Diffusion** |
| **Downstream Utility ($TSTR$)**| Moderate ($TSTR$ ROC-AUC 0.7853) | Good ($TSTR$ ROC-AUC 0.8266) | **Excellent** ($TSTR$ ROC-AUC 0.8362, +6.15% Recall gain) | **Diffusion** |
| **Segmentation Usefulness** | Weak (Silhouette = 0.1447) | **Excellent** (Silhouette = 0.2483 vs Real 0.2514) | Good (Silhouette = 0.2033) | **CTGAN** |
| **Computational Cost** | **Ultra-Fast** (1.2 s per 7,000 rows, $\mathcal{O}(1)$) | Fast (4.5 s per 7,000 rows, $\mathcal{O}(1)$) | Moderate (33.2 s per 7,000 rows, $\mathcal{O}(T)$) | **VAE** |

---

## 13. Project Limitations

- **Domain Constraints**: Unconstrained generative models occasionally output minor invalid category combinations (e.g. `InternetService = "No"` with `OnlineSecurity = "Yes"`), requiring post-processing rule masks in production.
- **Sampling Latency**: Tabular DDPM requires $1,000$ sequential reverse passes ($33.2$ s per $7,000$ rows) compared to single-pass VAE ($1.2$ s).
