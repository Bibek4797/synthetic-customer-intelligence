# Synthetic Customer Intelligence Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, research-oriented **Synthetic Customer Intelligence Platform** designed to evaluate whether deep generative models (**Variational Autoencoders**, **Conditional GANs**, and **Denoising Diffusion Models**) can generate high-quality synthetic customer data that preserves important statistical structures and downstream predictive utility without memorizing individual customer records.

---

## Central Research Question
> **"Can generative models (VAE, CTGAN, Diffusion) generate synthetic customer data that preserves important statistical structure and remains useful for downstream customer analytics without compromising privacy?"**

---

## Four Core Project Pillars

1. **Question 1: Business Motivation**: *Why do we need synthetic customer data?* (Privacy protection, GDPR compliance, instant sandbox data access).
2. **Question 2: Generative Paradigms**: *How do VAE, CTGAN, and Diffusion generate synthetic tabular data?* (PyTorch ELBO latent space, Mode-Specific Normalization WGAN-GP, and 1,000-step reverse score-matching denoising).
3. **Question 3: Statistical Fidelity**: *How similar is synthetic data to real customer data?* (KS test, Wasserstein distance, category proportions, Pearson/Spearman correlation matrices).
4. **Question 4: Downstream Utility**: *Is synthetic data actually useful for downstream ML and customer segmentation?* ($TRTR$ vs $TSTR$ vs $TRTS$ Augmentation on a fixed held-out real test set, plus $k=4$ KMeans customer persona matching).

---

## Executive Evidence-Based Model Scorecard

All metrics are derived directly from empirical experimental outputs evaluated on the IBM Telco Churn dataset ($7,043$ rows $\times 20$ columns):

| Dimension | Metric | VAE | CTGAN | Diffusion (DDPM) | Best Model |
|---|---|---|---|---|---|
| **Distribution Fidelity** | **Avg KS Statistic** ($\downarrow$) | 0.2170 | 0.1670 | **0.1356** | **Diffusion** |
| | **Avg Wasserstein Dist** ($\downarrow$) | 254.30 | 188.39 | **120.06** | **Diffusion** |
| | **Pearson Correlation MAE** ($\downarrow$) | 0.0511 | 0.1053 | **0.0225** | **Diffusion** |
| | **Categorical TVD** ($\downarrow$) | 0.0714 | **0.0291** | 0.0620 | **CTGAN** |
| **Downstream ML Utility ($TSTR$)**| **Logistic Regression ROC-AUC** ($\uparrow$) | 0.7853 | 0.8266 | **0.8362** | **Diffusion** |
| | **Random Forest ROC-AUC** ($\uparrow$) | 0.8105 | **0.8256** | 0.8220 | **CTGAN** |
| **Augmentation Gain** | **HistGradientBoosting Recall** ($\uparrow$) | 0.8128 | 0.8102 | **0.8155** | **Diffusion** |
| **Customer Segmentation** | **KMeans Silhouette Score** ($\uparrow$) | 0.1447 | **0.2483** | 0.2033 | **CTGAN (Real: 0.2514)** |
| **Privacy Risk Diagnostics** | **Median DCR Distance** ($\uparrow$) | **1.0186** | 1.0128 | 1.0156 | **VAE** |
| | **Exact Duplicates ($n$)** | **0** | **0** | **0** | **Tie (0 Dups)** |
| | **MIA ROC-AUC** ($\to 0.50$) | **0.4938** | 0.4955 | 0.4903 | **VAE / All Safe** |
| **Computational Cost** | **Training Duration** ($\downarrow$) | **35.2 s** | 215.0 s | 125.0 s | **VAE** |
| | **Sampling Duration ($7,043$ rows)** ($\downarrow$) | **1.2 s** | 4.5 s | 33.2 s | **VAE** |

---

## Production Deployment Recommendations

- **High-Accuracy Offline Data Augmentation**: **Tabular Diffusion (DDPM)** — Best correlation preservation ($MAE=0.0225$), highest $TSTR$ ROC-AUC ($0.8362$), $+6.15\%$ churner recall boost.
- **Customer Segmentation**: **CTGAN** — Preserves sharp multi-modal cluster boundaries ($0.2483$ Silhouette score vs Real $0.2514$).
- **Low-Latency Synthetic Data APIs**: **VAE** — Ultra-fast single-pass sampling ($1.2$ s per $7,000$ rows) and highest domain constraint pass rate ($94.29\%$).

---

## Installation & Usage

```bash
# Clone & Install Dependencies
git clone https://github.com/your-username/intelligence-customer-synthetic-generation.git
cd intelligence-customer-synthetic-generation
pip install -r requirements.txt

# Launch Interactive Streamlit Product Dashboard
streamlit run app/app.py
```

---

## Key Interview Documentation
- [Interview Core Topics Guide](file:///d:/Intelligence%20customer%20synthetic%20generation/reports/interview_core_topics.md) — Concise Q&A covering VAE, CTGAN, Diffusion, Evaluation, $TSTR$, Privacy, and Segmentation.
- [Final Project Scope Report](file:///d:/Intelligence%20customer%20synthetic%20generation/reports/final_project_scope.md) — Explanation of project boundaries and research rationalization.
- [Mathematical Implementation Audit](file:///d:/Intelligence%20customer%20synthetic%20generation/reports/mathematical_audit.md) — Line-by-line verification of PyTorch math equations.
