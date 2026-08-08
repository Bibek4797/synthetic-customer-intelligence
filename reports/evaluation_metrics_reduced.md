# Reduced Evaluation Metrics & Interview Formula Guide

This document outlines the streamlined, highly-interpretable evaluation framework for the **Synthetic Customer Intelligence Platform**. It details the core metrics retained, redundant metrics removed, justifications for scope reduction, and the exact short list of mathematical formulas required for interview defense.

---

## 1. Retained Core Evaluation Metrics

| Category | Retained Metric / Visualization | Primary Diagnostic Purpose | What Smaller / Larger Means | Limitation |
|---|---|---|---|---|
| **Continuous Distribution** | **Visual KDE / Histogram Overlay** | Qualitatively inspect distribution shapes, multi-modal peaks, and tails. | Overlapping curves indicate close distribution alignment. | Visual inspection is non-quantitative. |
| | **Kolmogorov-Smirnov (KS) Statistic** | Measures maximum vertical distance between real and synthetic CDFs. | $D_{\text{KS}} \to 0$ means identical distribution shapes; larger $D_{\text{KS}}$ means CDF deviation. | Insensitive to tail differences at extreme quantiles. |
| | **1D Wasserstein Distance ($W_1$)** | Measures absolute physical work (area between CDFs) to transform synthetic into real data. | $W_1 \to 0$ means close distribution match; larger $W_1$ means greater shape delta. | Scale-dependent; requires standardized inputs for fair cross-feature averaging. |
| **Categorical Proportions** | **Category Proportion Bar Charts (%)** | Compares frequency proportions across discrete levels (e.g. `Contract`). | Identical bar heights indicate preserved categorical level frequencies. | Does not capture multi-way categorical interactions. |
| **Feature Relationships** | **Pearson Correlation Heatmap & MAE** | Evaluates pair-wise linear feature relationships ($TotalCharges \approx tenure \times MonthlyCharges$). | Pearson MAE $\to 0$ indicates preserved linear feature dependencies. | Pearson correlation only measures linear relationships. |
| **Data Validity** | **Range & Level-Set Checks (%)** | Verifies non-negativity, valid numerical bounds, and valid categorical strings. | $100\%$ indicates zero out-of-bounds or invalid string categories. | Basic boundary check; does not guarantee complex joint constraint validity. |
| **Downstream ML Utility** | **Test ROC-AUC, F1, Recall** | Measures predictive retention ($TSTR$) and augmentation gain ($TRTS$) on real test set ($n=1,409$). | Higher scores indicate stronger retention of downstream predictive decision boundaries. | Task-dependent; evaluates utility specifically for binary churn classification. |
| **Customer Segmentation** | **$k=4$ KMeans Cluster Profiles & Sizes** | Evaluates whether broad customer business personas emerge in synthetic data. | Similar cluster sizes and persona profiles indicate preserved segment structure. | Cluster IDs are permutation-invariant; requires business profile matching. |
| **Privacy Risk Diagnostics** | **Distance to Closest Record (DCR) & Duplicates** | Evaluates training set record memorization and near-duplicate generation. | Larger DCR ($>1.0$) means synthetic samples inhabit density manifolds rather than memorized points. | Empirical risk diagnostic; does **NOT** provide formal $(\epsilon, \delta)$-Differential Privacy. |

---

## 2. Intentionally Removed / De-Emphasized Metrics

| Removed Metric | Category | Reason for Removal | Impact on Interview Defense |
|---|---|---|---|
| **Jensen-Shannon (JS) Divergence** | Categorical Metric | Redundant when category proportion bar charts and TVD are already reported. | Eliminates unnecessary metric clutter. |
| **Empirical KL Divergence** | Continuous Metric | Unbounded and asymmetric for empirical samples; inferior to Wasserstein distance. | Prevents confusion between VAE training KL loss and empirical data evaluation. |
| **Hellinger / Energy / MMD Distances** | Distribution Distance | Overlapping mathematical formulas that add no new diagnostic insight beyond KS & Wasserstein. | Reduces formulas to memorize for placement interviews. |
| **Arbitrary Composite Quality Score** | Composite Index | Arbitrary weighted scalar scores (e.g. VAE=82, CTGAN=91) mask specific model trade-offs. | Forces evidence-based trade-off explanations instead of fake numbers. |

> [!IMPORTANT]
> **KL Divergence Clarification**:
> KL Divergence remains **strictly in the VAE mathematical architecture** as part of the Evidence Lower Bound (ELBO) training objective. It has been removed only as an empirical synthetic data quality evaluation metric.

---

## 3. Evidence-Based Model Comparison Matrix

Instead of arbitrary weighted numbers, models are evaluated across 6 core dimensions using concise empirical observations:

| Evaluation Dimension | VAE | CTGAN | Diffusion (DDPM) | Best Performing Model |
|---|---|---|---|---|
| **Distribution Fidelity** | Moderate (Continuous mode-smoothing) | Good (VGM preserves multi-modal peaks) | **Excellent** (Lowest KS stat 0.1356 & Wasserstein dist 120.06) | **Diffusion** |
| **Categorical Preservation** | Moderate (TVD = 0.0714) | **Excellent** (Lowest TVD = 0.0291) | Good (TVD = 0.0620) | **CTGAN** |
| **Relationship Preservation** | Moderate (Pearson MAE = 0.0511) | Weak (Pearson MAE = 0.1053) | **Excellent** (Lowest Pearson MAE = 0.0225) | **Diffusion** |
| **Downstream Utility ($TSTR$)**| Moderate ($TSTR$ ROC-AUC = 0.7853) | Good ($TSTR$ ROC-AUC = 0.8266) | **Excellent** ($TSTR$ ROC-AUC = 0.8362, +6.15% Recall gain) | **Diffusion** |
| **Segmentation Usefulness** | Weak (Silhouette = 0.1447) | **Excellent** (Silhouette = 0.2483 vs Real 0.2514) | Good (Silhouette = 0.2033) | **CTGAN** |
| **Computational Cost** | **Ultra-Fast** (1.2 s per 7,000 rows, $\mathcal{O}(1)$) | Fast (4.5 s per 7,000 rows, $\mathcal{O}(1)$) | Moderate (33.2 s per 7,000 rows, $\mathcal{O}(T)$) | **VAE** |

---

## 4. Final Essential Mathematical Formulas to Know

### A. Kolmogorov-Smirnov (KS) Statistic
$$D_{\text{KS}} = \sup_x \left|F_{\text{real}}(x) - F_{\text{syn}}(x)\right|$$
*Measures maximum vertical distance between real and synthetic empirical cumulative distribution functions (CDFs).*

### B. 1D Wasserstein Distance ($W_1$)
$$W_1(P_{\text{real}}, P_{\text{syn}}) = \int_{-\infty}^{\infty} \left|F_{\text{real}}(x) - F_{\text{syn}}(x)\right| dx$$
*Measures absolute area between CDFs (physical work to transform synthetic into real distribution).*

### C. Pearson Correlation Coefficient ($r$)
$$r_{X, Y} = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$

### D. Downstream Classification Metrics
- **Recall (Sensitivity)**: $\frac{TP}{TP + FN}$ (*Percentage of actual churners correctly identified*)
- **Precision**: $\frac{TP}{TP + FP}$ (*Percentage of flagged churners who actually churned*)
- **F1-Score**: $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ (*Harmonic mean of precision and recall*)

### E. VAE Evidence Lower Bound (ELBO) & KL Divergence Loss
$$\mathcal{L}_{\text{ELBO}} = \text{MSE}(\mathbf{x}_{\text{num}}, \hat{\mathbf{x}}_{\text{num}}) + \sum_k \text{CCE}(\mathbf{x}_{\text{cat}, k}, \hat{\mathbf{x}}_{\text{cat}, k}) + \beta \cdot D_{\text{KL}}\left(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right)$$
$$D_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^{16} \left(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\right)$$

### F. CTGAN WGAN-GP Loss & Gradient Penalty
$$\mathcal{L}_D = -\mathbb{E}_{\mathbf{x}}[D(\mathbf{x}, \mathbf{c})] + \mathbb{E}_{\hat{\mathbf{x}}}[D(\hat{\mathbf{x}}, \mathbf{c})] + \lambda_{\text{GP}} \mathbb{E}_{\tilde{\mathbf{x}}}\left[\left(\|\nabla_{\tilde{\mathbf{x}}} D(\tilde{\mathbf{x}}, \mathbf{c})\|_2 - 1\right)^2\right]$$

### G. DDPM Noise Prediction Loss
$$\mathcal{L}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\left[\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\right\|^2\right]$$
