# Comprehensive Data Science & Machine Learning Learning Guide

Welcome to the **Comprehensive Learning Guide** for the **Synthetic Customer Intelligence Platform**. This document provides an interview-ready, mathematically rigorous breakdown of every statistical concept, machine learning model, generative architecture, evaluation metric, and privacy diagnostic used throughout this project.

---

## 1. Data & Statistical Foundations

### 1.1 Exploratory Data Analysis & Feature Distributions
- **Problem Solved**: Understanding marginal densities, central tendencies (mean, median), dispersions (standard deviation, IQR), and skewness before fitting generative or predictive models.
- **Why Needed in Project**: Customer data contains mixed numerical variables (`tenure`, `MonthlyCharges`, `TotalCharges`) that are non-Gaussian, multi-modal, and right-skewed.
- **Mathematical Intuition**: Skewness measures distribution asymmetry:
  $$\text{Skewness} = \mathbb{E}\left[\left(\frac{X - \mu}{\sigma}\right)^3\right]$$
- **Implementation Intuition**: Continuous features with zero tenure must be handled gracefully (`TotalCharges` imputed/coerced to `0.0`).
- **Selection Rationale**: Handled via `MinMaxScaler` and logarithmic/power transforms where appropriate.
- **Alternatives**: Standardizing without log-transforms; rejected because extreme right-skewed features distort gradient updates in deep neural networks.
- **Interviewer Question**: *"How do you handle multi-modal continuous distributions when training generative models?"*
  - **Answer**: Standard scaling assumes a single Gaussian $\mathcal{N}(\mu, \sigma^2)$. In CTGAN, we use **Mode-Specific Normalization (VGM)**, which fits a Variational Gaussian Mixture model (10 modes) to decompose each scalar into a mode selection vector $\boldsymbol{\beta}$ and a bounded unimodal scalar offset $\alpha \in [-1, 1]$.

---

### 1.2 Correlation & Categorical Association Measures
- **Problem Solved**: Quantifying pair-wise feature relationships across continuous-continuous, continuous-categorical, and categorical-categorical pairs.
- **Why Needed in Project**: Generative models must preserve true feature dependencies ($TotalCharges \approx tenure \times MonthlyCharges$).
- **Mathematical Formulations**:
  1. **Pearson Linear Correlation ($r$)**:
     $$r_{X, Y} = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y}$$
  2. **Spearman Rank Correlation ($\rho$)**: Pearson correlation computed on ranked variables, detecting non-linear monotonic relationships:
     $$\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$
  3. **Cramér's V Categorical Association ($V$)**: Measures association between two nominal categorical variables based on $\chi^2$ contingency tables:
     $$V = \sqrt{\frac{\chi^2 / n}{\min(k - 1, r - 1)}}$$
- **Why Selected**: Cramér's V bounded in $[0, 1]$ avoids forcing linear Pearson assumptions onto discrete categorical pairs (e.g. `Contract` vs `PaymentMethod`).
- **Interviewer Question**: *"Why is Pearson correlation insufficient for tabular datasets?"*
  - **Answer**: Pearson only measures linear relationships between continuous variables. It fails to capture monotonic non-linear dependencies (which Spearman captures) and cannot be computed directly on nominal categorical level sets (where Cramér's V is required).

---

### 1.3 Statistical Hypothesis Testing (KS, Mann-Whitney U, $\chi^2$)
- **Problem Solved**: Quantifying whether synthetic sample distributions deviate significantly from real data distributions.
- **Formulations**:
  - **Kolmogorov-Smirnov (KS) Test**: Maximum vertical distance between two cumulative distribution functions (CDFs) $F_1(x)$ and $F_2(x)$:
    $$D_{\text{KS}} = \sup_x |F_{\text{real}}(x) - F_{\text{syn}}(x)|$$
  - **1D Wasserstein Distance (Earth Mover's Distance)**:
    $$W_1(P, Q) = \int_{-\infty}^{\infty} |F_P(x) - F_Q(x)| dx$$
- **Interviewer Question**: *"Why report Wasserstein distance alongside KS test $p$-values?"*
  - **Answer**: At large sample sizes ($n=7,043$), even tiny insignificant distribution deltas yield $p < 0.05$ in KS tests. Wasserstein distance measures the absolute physical effort (area between CDFs) required to transform synthetic data into real data, providing a stable, scale-aware continuous metric.

---

## 2. Baseline Machine Learning Models & Evaluation

### 2.1 Downstream Classifiers (Logistic Regression, Decision Trees, Random Forests, Gradient Boosting)
- **Problem Solved**: Establishing baseline customer churn predictive utility on real data ($TRTR$) to evaluate synthetic data ($TSTR$).
- **Model Breakdown**:
  - **Logistic Regression**: Linear log-odds model $\log \frac{p}{1-p} = \mathbf{w}^T \mathbf{x} + b$. High interpretability (odds ratios), sensitive to non-linear feature interactions.
  - **Decision Tree**: Non-parametric greedy recursive partitioning splitting on Gini impurity $I_G(p) = 1 - \sum p_i^2$. Prone to overfitting.
  - **Random Forest**: Ensemble of decorrelated decision trees using Bootstrap Aggregation (Bagging) and random feature subspace selection. Reduces variance $\operatorname{Var}(\bar{X}) = \rho \sigma^2 + \frac{1-\rho}{B} \sigma^2$.
  - **HistGradientBoosting**: Sequential ensemble of shallow decision trees optimizing loss via gradient descent in function space:
    $$F_m(x) = F_{m-1}(x) + \gamma_m h_m(x)$$
    Uses binning to accelerate histogram construction on large continuous features.

---

### 2.2 Evaluation Metrics (ROC-AUC, PR-AUC, F1-Score, Brier Score)
- **Class Imbalance**: Churn rate is 26.54%. Relying on raw Accuracy (73.46% baseline by predicting all non-churn) is dangerously misleading.
- **Formulations**:
  - **Recall (Sensitivity)**: $\frac{TP}{TP + FN}$ — Critical for customer retention (flagging actual churners).
  - **Precision**: $\frac{TP}{TP + FP}$ — Measures cost efficiency of retention campaigns.
  - **ROC-AUC**: Area under True Positive Rate vs False Positive Rate curve across all classification thresholds.
  - **PR-AUC**: Area under Precision vs Recall curve. **Superior to ROC-AUC under severe class imbalance** because PR-AUC focuses exclusively on the minority positive class.
  - **Brier Score (Probability Calibration)**:
    $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N (f_i - y_i)^2$$
    Measures how accurately predicted probabilities $f_i \in [0, 1]$ reflect true empirical frequencies.

---

## 3. Variational Autoencoder (VAE) Architecture

### 3.1 Mathematical Foundation & ELBO Derivation
- **Problem Solved**: Learning a low-dimensional continuous latent space $\mathbf{z} \in \mathbb{R}^{d_z}$ that models data distribution $P(\mathbf{x})$.
- **Why Simple Autoencoders Fail**: Standard autoencoders map inputs to arbitrary discrete latent points without structural continuity, making random latent sampling $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ yield unrealistic noise outputs.
- **Evidence Lower Bound (ELBO)**:
  $$\log P(\mathbf{x}) \ge \mathbb{E}_{q_{\phi}(\mathbf{z} \mid \mathbf{x})}[\log P_{\theta}(\mathbf{x} \mid \mathbf{z})] - D_{\text{KL}}(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel P(\mathbf{z}))$$
  - **Term 1 (Reconstruction Loss)**: Forces decoder $P_{\theta}(\mathbf{x} \mid \mathbf{z})$ to reconstruct inputs accurately.
  - **Term 2 (KL Divergence Regularization)**: Forces encoder distribution $q_{\phi}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$ to match standard normal prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$:
    $$D_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^{d_z} \left(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\right)$$

---

### 3.2 Reparameterization Trick
- **Problem**: Sampling $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ is non-differentiable ($\frac{\partial \mathbf{z}}{\partial \boldsymbol{\mu}}$ is undefined), blocking stochastic gradient descent (SGD).
- **Solution**: Isolate stochasticity into an independent random noise vector $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
  $$\mathbf{z} = \boldsymbol{\mu}(\mathbf{x}) + \boldsymbol{\sigma}(\mathbf{x}) \odot \boldsymbol{\epsilon}$$
  Now, gradients flow smoothly through deterministic vectors $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$!

---

### 3.3 Limitations & Posterior Collapse
- **Posterior Collapse**: Occurs when KL divergence term dominates, forcing $\boldsymbol{\mu} \to \mathbf{0}$ and $\boldsymbol{\sigma} \to \mathbf{1}$. The decoder ignores latent vector $\mathbf{z}$ entirely and generates average unconditioned means.
- **Mitigation**: **KL Annealing** — Linearly scaling weight $\beta$ from $0 \to 1$ over the first 30 training epochs.

---

## 4. Conditional Tabular GAN (CTGAN) Architecture

### 4.1 Minimax Game & WGAN-GP Loss
- **Problem Solved**: Generative Adversarial Networks (GANs) pit a Generator $G_{\theta}(\mathbf{z})$ against a Discriminator/Critic $D_{\omega}(\mathbf{x})$.
- **Why Vanilla GANs Fail on Tabular Data**: Standard Minimax GANs optimize Jensen-Shannon divergence. On discrete tabular encodings, Discriminators quickly achieve 100% accuracy, causing vanishing gradients ($\nabla_{\theta} G \to \mathbf{0}$).
- **Wasserstein GAN with Gradient Penalty (WGAN-GP)**: Uses Wasserstein-1 (Earth Mover's) distance with an unconstrained Critic $D(\mathbf{x}) \in \mathbb{R}$:
  $$\mathcal{L}_D = -\mathbb{E}_{\mathbf{x} \sim P_{\text{real}}}[D(\mathbf{x})] + \mathbb{E}_{\hat{\mathbf{x}} \sim P_{\text{syn}}}[D(\hat{\mathbf{x}})] + \lambda_{\text{GP}} \mathbb{E}_{\tilde{\mathbf{x}}}\left[(\|\nabla_{\tilde{\mathbf{x}}} D(\tilde{\mathbf{x}})\|_2 - 1)^2\right]$$
  where $\lambda_{\text{GP}} = 10.0$ penalizes gradients deviating from unit norm on interpolated samples $\tilde{\mathbf{x}} = \epsilon \mathbf{x} + (1-\epsilon) \hat{\mathbf{x}}$.

---

### 4.2 Mode-Specific Normalization (VGM) & Training-by-Sampling
- **Mode Collapse**: Standard GANs trained on multi-modal continuous distributions (e.g. `tenure` peaks at 1 and 72 months) collapse to generating values around a single average mode.
- **CTGAN Solution**:
  1. Fit Variational Gaussian Mixture (VGM with 10 modes) per continuous feature.
  2. Represent each scalar as mode assignment vector $\boldsymbol{\beta}$ (Softmax) and binned offset $\alpha \in [-1, 1]$ (Tanh).
  3. **Training-by-Sampling**: Conditionally sample categorical values $\mathbf{c}$ inversely proportional to log frequency during mini-batch generation to ensure rare categories are presented to the Generator equally often.

---

## 5. Tabular Denoising Diffusion Models (DDPM)

### 5.1 Forward Noise Addition & Closed-Form Sampling
- **Forward Process**: Gradually adds Gaussian noise to clean data $\mathbf{x}_0$ over $T = 1,000$ steps:
  $$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t} \mathbf{x}_{t-1}, \beta_t \mathbf{I})$$
- **Closed-Form Direct Sampling**:
  $$\mathbf{x}_t = \sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
  where $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$.

---

### 5.2 Denoising Network & Noise Prediction Loss
- **Denoising Network**: Deep Residual MLP $\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)$ with sinusoidal time step embeddings $\mathbf{t}_{\text{emb}}$.
- **Simplified MSE Objective**:
  $$\mathcal{L}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\|^2\right]$$
- **Reverse Ancestral Sampling Loop ($T \to 0$)**:
  $$\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\right) + \sqrt{\sigma_t^2} \mathbf{z}, \quad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

---

## 6. Synthetic Data Evaluation & Privacy Framework

### 6.1 Downstream Utility ($TRTR$ vs $TSTR$)
- **$TRTR$ (Train on Real, Test on Real)**: Upper baseline reference.
- **$TSTR$ (Train on Synthetic, Test on Real)**: Evaluates whether synthetic data retains true predictive decision boundaries.
- **Golden Rule**: **The real test set ($n=1,409$) must remain completely untouched during preprocessing and generative training.**

---

### 6.2 Privacy & Memorization Diagnostics
- **Distance to Closest Record (DCR)**: Minimum Euclidean distance from synthetic record $\hat{\mathbf{x}}_i$ to nearest real training record $\mathbf{x}_{\text{train}, j}$:
  $$DCR(\hat{\mathbf{x}}_i) = \min_j \|\hat{\mathbf{x}}_i - \mathbf{x}_{\text{train}, j}\|_2$$
- **Membership Inference Attack (MIA)**: Evaluates whether $DCR(\mathbf{x}_{\text{train}}) < DCR(\mathbf{x}_{\text{test}})$. If an MIA classifier achieves ROC-AUC $\approx 0.50$, the generative model is empirically safe against membership leakage.
