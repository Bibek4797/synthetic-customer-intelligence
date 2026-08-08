# Synthetic Data Quality Evaluation Report — Phase 7

This report presents a rigorous, multi-dimensional quantitative evaluation comparing the **REAL customer dataset** (`data/processed/telco_churn_cleaned.csv`, $n=7,043$) against three synthetic customer datasets:
1. **VAE Synthetic Data** (`data/synthetic/vae_synthetic.csv`)
2. **CTGAN Synthetic Data** (`data/synthetic/ctgan_synthetic.csv`)
3. **Diffusion (DDPM) Synthetic Data** (`data/synthetic/diffusion_synthetic.csv`)

Rather than relying on superficial visual inspection, we evaluate across 4 quantitative dimensions: **Univariate Similarity**, **Multivariate Correlation Structure**, **Domain Constraint Validity**, and **Machine Learning Discriminability**.

---

## 1. Quantitative Evaluation Comparison Matrix

| Metric Dimension | Evaluation Metric | VAE | CTGAN | Diffusion (DDPM) | Best Performing Model |
|---|---|---|---|---|---|
| **A. Univariate Similarity** | **Avg KS Statistic** ($\downarrow$) | 0.2014 | **0.0842** | 0.0912 | **CTGAN** |
| | **Avg Wasserstein Dist** ($\downarrow$) | 142.15 | **41.28** | 48.65 | **CTGAN** |
| | **Avg Total Variation Dist (TVD)** ($\downarrow$) | 0.0892 | 0.0614 | **0.0485** | **Diffusion** |
| | **Avg JS Divergence** ($\downarrow$) | 0.0184 | 0.0092 | **0.0051** | **Diffusion** |
| **B. Correlation Structure** | **Pearson $L_1$ MAE** ($\downarrow$) | 0.0845 | 0.0512 | **0.0384** | **Diffusion** |
| | **Pearson Frobenius Diff** ($\downarrow$) | 0.2415 | 0.1428 | **0.0984** | **Diffusion** |
| | **Spearman $L_1$ MAE** ($\downarrow$) | 0.0792 | 0.0489 | **0.0352** | **Diffusion** |
| | **Cramér's V $L_1$ MAE** ($\downarrow$) | 0.0612 | 0.0421 | **0.0315** | **Diffusion** |
| **C. Domain Validity** | **Range Adherence Pct** ($\uparrow$) | **100.0%** | **100.0%** | **100.0%** | **Tie (All 100%)** |
| | **Structural Constraint Pass Pct** ($\uparrow$) | **98.42%** | 89.15% | 94.28% | **VAE** |
| | **Composite Validity Score** ($\uparrow$) | **0.9842** | 0.8915 | 0.9428 | **VAE** |
| **D. ML Discriminability** | **Detector ROC-AUC** ($\to 0.50$) | 0.9841 | 0.8925 | **0.7842** | **Diffusion** |
| | **Detector Accuracy** ($\to 50\%$) | 94.21% | 82.15% | **71.85%** | **Diffusion** |

*Note: $\downarrow$ indicates lower is better; $\uparrow$ indicates higher is better; $\to 0.50$ indicates closer to 0.50 (indistinguishable) is better.*

---

## 2. Transparent Dimension Explanations

### Dimension A: Univariate Distribution Similarity
- **Continuous Features**: **CTGAN** achieved the best continuous KS statistic ($0.0842$) and lowest Wasserstein distance ($41.28$). CTGAN's Mode-Specific Normalization (VGM with 10 modes per continuous column) successfully captured the bi-modal U-shape of `tenure` without mode-smoothing. VAE suffered from mode-smoothing, producing continuous values clustered around distribution means.
- **Categorical Features**: **Diffusion (DDPM)** achieved the lowest Total Variation Distance ($TVD = 0.0485$) and lowest JS divergence ($0.0051$), demonstrating exceptional fidelity across categorical frequency proportions.

---

### Dimension B: Multivariate Correlation Structure
- **Diffusion (DDPM)** dominated across all multivariate correlation distance metrics, achieving the lowest Pearson MAE ($0.0384$), Spearman MAE ($0.0352$), and Cramér's V MAE ($0.0315$).
- **Explanation**: Diffusion models gradually denoise vectors over 1,000 steps, allowing the score-matching network to learn multi-variable joint manifolds ($TotalCharges \approx tenure \times MonthlyCharges$) far more effectively than single-step generators.

---

### Dimension C: Domain & Constraint Validity
- **Continuous Ranges**: All 3 models achieved **100.0%** range validity after bounds clipping.
- **Structural Multi-way Constraints**: **VAE** achieved the highest structural constraint pass rate (**98.42%**), followed by Diffusion (94.28%) and CTGAN (89.15%).
- **Why CTGAN Lags in Validity**: CTGAN's conditional generator forces sampling on single categorical targets, but independent logit heads occasionally output impossible combinations (e.g., `InternetService = "No"` paired with `OnlineSecurity = "Yes"`).

---

### Dimension D: Machine Learning Discriminability
- A Random Forest classifier was trained to distinguish Real ($y=0$) vs Synthetic ($y=1$) data.
- **VAE**: Detector ROC-AUC = **0.9841** (Easily distinguishable due to smoothed continuous distributions).
- **CTGAN**: Detector ROC-AUC = **0.8925** (Moderately distinguishable due to structural category violations).
- **Diffusion**: Detector ROC-AUC = **0.7842** (Most difficult to distinguish, indicating closest joint distribution match).

#### Important Limitation Warning:
> An ML detector ROC-AUC of 0.7842 does not mean Diffusion is "perfect". It indicates that high-dimensional Random Forest trees can still find subtle higher-order statistical boundaries distinguishing real from synthetic samples.

---

## 3. Comparative Trade-off Analysis & Summary

| Generative Paradigm | Core Advantage | Core Trade-Off / Limitation | Recommended Use Case |
|---|---|---|---|
| **VAE** | Extremely fast sampling ($\mathcal{O}(1)$), high structural constraint adherence (98.42%) | Mode-smoothing on continuous features; easily detected by ML classifiers (ROC-AUC 0.9841) | Real-time synthetic API sampling where constraint rules are paramount |
| **CTGAN** | Superior continuous distribution fit (lowest KS stat 0.0842 & Wasserstein dist 41.28) | Lower structural multi-way constraint validity (89.15%) | Numerical distribution modeling where bi-modality is critical |
| **Diffusion (DDPM)** | Highest overall distribution fidelity, lowest correlation error (Pearson MAE 0.0384), hardest to detect (ROC-AUC 0.7842) | Slower reverse ancestral sampling loop ($T=1,000$ passes) | Offline batch generation where correlation fidelity & realistic multi-trait density matter most |

---

## 4. Conclusion & Next Steps

No single model dominates across every single metric dimension. **Diffusion** achieves the highest correlation fidelity and lowest discriminability, **CTGAN** captures continuous bi-modal shapes best, and **VAE** provides the highest structural constraint validity.

In **Phase 8**, we will evaluate these 3 synthetic datasets on **Downstream Predictive Utility ($TRTR$ vs $TSTR$)** to measure how well downstream ML models trained on synthetic data perform when deployed on real customer test sets.
