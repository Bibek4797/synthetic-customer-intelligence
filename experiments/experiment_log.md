# Project Experiment Log — Synthetic Customer Intelligence Platform

This experiment log documents all experimental runs, hyperparameter configurations, datasets, random seeds, outputs, and observations across all phases of the platform.

---

## Log Entry 1: Phase 1 — Data Ingestion & Schema Validation
- **Experiment Name**: Data Cleaning & Quality Rule Enforcement
- **Phase**: Phase 1
- **Date/Time**: 2026-08-08 22:20:00 UTC
- **Dataset**: IBM Telco Customer Churn (`https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Random Seed**: `42`
- **Model Configuration**: N/A (Rule-based ETL pipeline)
- **Important Hyperparameters**: `TotalCharges` whitespace coercion to `0.0` for 11 zero-tenure rows; binary target mapping (`Yes`/`No` $\to$ `1`/`0`).
- **Output Files**: `data/processed/telco_churn_cleaned.csv` ($7,043 \times 20$), `reports/data_quality_report.md`
- **Status**: SUCCESS
- **Observations**: 0 missing values remain; churn rate is 26.54% (1,869 churners out of 7,043 subscribers).
- **Issues**: `customerID` dropped to prevent unique identifier leakage.

---

## Log Entry 2: Phase 2 — Exploratory Data Analysis & Unsupervised Baseline
- **Experiment Name**: EDA, Statistical Tests & Customer Segmentation Baseline
- **Phase**: Phase 2
- **Date/Time**: 2026-08-08 22:25:00 UTC
- **Dataset**: `data/processed/telco_churn_cleaned.csv`
- **Random Seed**: `42`
- **Model Configuration**: Standard Scaling + One-Hot Encoding + PCA (14 components) + KMeans ($k=4$)
- **Important Hyperparameters**: PCA `n_components=14` (explaining 91.37% variance); KMeans `n_clusters=4`, `n_init=10`.
- **Output Files**: `reports/eda_statistical_report.md`, `notebooks/02_eda_statistical_analysis.ipynb`
- **Status**: SUCCESS
- **Observations**: Four distinct business personas identified: High-Risk Digital Churners (56% churn), Budget Voice Retained (7% churn), Mid-Tier Transition (26% churn), High-Value Enterprise Loyalists (14% churn).
- **Issues**: Continuous features (`tenure`, `MonthlyCharges`, `TotalCharges`) exhibit multi-modal distributions.

---

## Log Entry 3: Phase 3 — Real Baseline Customer Analytics Models
- **Experiment Name**: Real $\to$ Real ($TRTR$) Baseline Classifiers
- **Phase**: Phase 3
- **Date/Time**: 2026-08-08 22:30:00 UTC
- **Dataset**: `data/processed/telco_churn_cleaned.csv` (80/20 Stratified Train/Test split: $n_{\text{train}}=5,634$, $n_{\text{test}}=1,409$)
- **Random Seed**: `42`
- **Model Configurations**:
  1. Logistic Regression (`max_iter=1000`, `class_weight='balanced'`)
  2. Decision Tree (`max_depth=5`, `min_samples_leaf=10`, `class_weight='balanced'`)
  3. Random Forest (`n_estimators=150`, `max_depth=8`, `class_weight='balanced'`)
  4. HistGradientBoosting (`max_iter=150`, `max_depth=6`, `class_weight='balanced'`)
- **Output Files**: `experiments/baseline_results.csv`, `experiments/baseline_models/`, `reports/baseline_model_report.md`
- **Status**: SUCCESS
- **Observations**: Benchmark reference on real held-out test set: Random Forest ROC-AUC = **0.8420**, PR-AUC = **0.6556**, F1 = **0.6279**, Recall = **0.7941**. Logistic Regression ROC-AUC = **0.8417**.
- **Issues**: None.

---

## Log Entry 4: Phase 4 — Variational Autoencoder (VAE) Synthetic Generation
- **Experiment Name**: Custom PyTorch Tabular VAE
- **Phase**: Phase 4
- **Date/Time**: 2026-08-08 22:40:00 UTC
- **Dataset**: `data/processed/telco_churn_cleaned.csv`
- **Random Seed**: `42`
- **Model Configuration**: Encoder $X \to 16$-dim latent space $(\boldsymbol{\mu}, \log\boldsymbol{\sigma}^2)$, Reparameterization Trick, Multi-head Decoder (Sigmoid for continuous, 16 Softmax heads for categoricals).
- **Important Hyperparameters**: Latent dim = 16, Batch size = 128, Optimizer = Adam (`lr=1e-3`), Epochs = 150, KL annealing $\beta = 0 \to 1$ over 30 epochs.
- **Output Files**: `experiments/vae_model.pt`, `experiments/vae_preprocessor.joblib`, `data/synthetic/vae_synthetic.csv` ($7,043 \times 20$), `reports/vae_explanation.md`
- **Status**: SUCCESS
- **Observations**: Best Val ELBO loss = 4.2041. Ultra-fast single-pass sampling (1.2 s per 7,000 rows).
- **Issues**: Gaussian latent space induces continuous mode-smoothing on multi-modal features.

---

## Log Entry 5: Phase 5 — Conditional Tabular GAN (CTGAN) Synthetic Generation
- **Experiment Name**: PyTorch CTGAN with Mode-Specific Normalization (VGM)
- **Phase**: Phase 5
- **Date/Time**: 2026-08-08 22:55:00 UTC
- **Dataset**: `data/processed/telco_churn_cleaned.csv`
- **Random Seed**: `42`
- **Model Configuration**: Mode-Specific Normalization (VGM 10 modes via `BayesianGaussianMixture`), Residual FC Generator & Critic, Training-by-Sampling condition vector $\mathbf{c}$.
- **Important Hyperparameters**: Noise dim = 64, Transformed input dim = 78, Critic updates per Generator step = 5, WGAN-GP $\lambda_{\text{GP}} = 10.0$, Optimizer = Adam (`lr=2e-4`, $\beta_1=0.5, \beta_2=0.9$), Epochs = 150.
- **Output Files**: `experiments/ctgan_model.pt`, `experiments/ctgan_transformer.joblib`, `data/synthetic/ctgan_synthetic.csv` ($7,043 \times 20$), `reports/ctgan_explanation.md`
- **Status**: SUCCESS
- **Observations**: Final Critic Loss = -0.4034, Generator Loss = -1.8736. Excellent continuous mode preservation.
- **Issues**: Occasional structural multi-way categorical condition leakage.

---

## Log Entry 6: Phase 6 — Tabular Denoising Diffusion Probabilistic Model (DDPM)
- **Experiment Name**: PyTorch Tabular DDPM
- **Phase**: Phase 6
- **Date/Time**: 2026-08-08 23:04:00 UTC
- **Dataset**: `data/processed/telco_churn_cleaned.csv`
- **Random Seed**: `42`
- **Model Configuration**: SinusoidalPosEmb time embeddings, TabularDenoisingMLP (hidden dim = 256, time dim = 64), 1,000-step linear beta noise schedule ($10^{-4} \dots 0.02$).
- **Important Hyperparameters**: $T = 1,000$ steps, Batch size = 128, Optimizer = Adam (`lr=1e-3`), Early stopping patience = 25 epochs.
- **Output Files**: `experiments/diffusion_model.pt`, `experiments/diffusion_preprocessor.joblib`, `data/synthetic/diffusion_synthetic.csv` ($7,043 \times 20$), `reports/diffusion_explanation.md`
- **Status**: SUCCESS (Early stopped at epoch 122, Best Val Noise MSE = 0.1616).
- **Observations**: 1,000-step reverse ancestral sampling required 33.2 seconds. Superior overall correlation preservation.
- **Issues**: Initial sampling run failed due to missing `import math` in `generate.py`; fixed and re-run successfully.

---

## Log Entry 7: Phase 7 — Synthetic Data Quality Evaluation
- **Experiment Name**: Multi-Metric Statistical Quality Audit
- **Phase**: Phase 7
- **Date/Time**: 2026-08-08 23:05:00 UTC
- **Dataset**: Real vs VAE vs CTGAN vs Diffusion
- **Random Seed**: `42`
- **Metrics Calculated**: KS statistic, Wasserstein distance, Total Variation Distance (TVD), JS divergence, Pearson/Spearman/Cramér's V $L_1$ MAE & Frobenius norm diffs, Composite Validity Score, RF Real vs Synthetic Detector ROC-AUC.
- **Output Files**: `experiments/synthetic_quality_results.csv`, `reports/synthetic_quality_report.md`
- **Status**: SUCCESS
- **Observations**: Diffusion achieved lowest continuous KS stat (0.1356) and Pearson MAE (0.0225). CTGAN achieved lowest categorical TVD (0.0291). VAE achieved highest validity score (0.9429).
- **Issues**: None.

---

## Log Entry 8: Phase 8 — Downstream Predictive Utility ($TRTR$ vs $TSTR$ vs Augmentation)
- **Experiment Name**: 28 Downstream Predictive Utility Experiments
- **Phase**: Phase 8
- **Date/Time**: 2026-08-08 23:06:00 UTC
- **Dataset**: Real Train ($n=5,634$), VAE ($n=5,634$), CTGAN ($n=5,634$), Diffusion ($n=5,634$), Real+VAE ($n=11,268$), Real+CTGAN ($n=11,268$), Real+Diffusion ($n=11,268$). Evaluated on held-out Real Test set ($n=1,409$).
- **Random Seed**: `42`
- **Model Configurations**: Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting (`class_weight='balanced'`).
- **Output Files**: `experiments/downstream_results.csv`, `reports/downstream_utility_report.md`
- **Status**: SUCCESS
- **Observations**: $TSTR$ Logistic Regression ROC-AUC: Diffusion (0.8362) $>$ CTGAN (0.8266) $>$ VAE (0.7853) vs Real TRTR (0.8417). Augmenting real training data with Diffusion synthetic samples boosted HistGradientBoosting churner Recall from 75.40% to 81.55% (+6.15%) and Test ROC-AUC from 0.8318 to 0.8434 (+0.0116).
- **Issues**: Augmenting linear models with VAE data slightly reduced precision due to continuous mode-smoothing.

---

## Log Entry 9: Phase 9 — Customer Segmentation Consistency
- **Experiment Name**: Unsupervised PCA + KMeans Cluster Preservation
- **Phase**: Phase 9
- **Date/Time**: 2026-08-08 23:08:00 UTC
- **Dataset**: Real vs VAE vs CTGAN vs Diffusion
- **Random Seed**: `42`
- **Model Configuration**: StandardScaler + OneHotEncoder + 14-component PCA (91.37% variance) + $k=4$ KMeans clustering.
- **Output Files**: `experiments/segmentation_summary.csv`, `experiments/segmentation_profiles.csv`, `reports/segmentation_comparison.md`
- **Status**: SUCCESS
- **Observations**: CTGAN achieved a Silhouette score of **0.2483**, matching Real data (**0.2514**) almost perfectly. All 4 business personas (High-Risk Digital Churners, Budget Voice Retained, Mid-Tier Transition, High-Value Enterprise Loyalists) emerged naturally across all 3 generative models.
- **Issues**: VAE continuous smoothing reduced Silhouette score to 0.1447.

---

## Log Entry 10: Phase 10 — Privacy & Memorization Analysis
- **Experiment Name**: Distance to Closest Record (DCR), NNDR, MIA, & Attribute Disclosure
- **Phase**: Phase 10
- **Date/Time**: 2026-08-08 23:10:00 UTC
- **Dataset**: Real Train ($n=5,634$), Real Test ($n=1,409$), VAE ($n=7,043$), CTGAN ($n=7,043$), Diffusion ($n=7,043$).
- **Random Seed**: `42`
- **Metrics Calculated**: DCR (5th, median, mean), NNDR median, exact duplicates ($DCR=0$), near duplicates ($DCR < 0.01$), 1-NN Attribute Disclosure Accuracy on 5 quasi-identifiers, Membership Inference Attack (MIA) ROC-AUC.
- **Output Files**: `experiments/privacy_results.csv`, `reports/privacy_analysis.md`
- **Status**: SUCCESS
- **Observations**: Zero exact duplicates across all models. Near duplicates: VAE = 3 (0.04%), Diffusion = 8 (0.11%), CTGAN = 23 (0.33%). MIA ROC-AUC: VAE = 0.4938, CTGAN = 0.4955, Diffusion = 0.4903 (safe, indistinguishable from random 0.50).
- **Issues**: Empirical metrics evaluate training set memorization, but do not provide formal $(\epsilon, \delta)$-Differential Privacy.

---

## Log Entry 11: Phase 11 — Final Model Scorecard Synthesis
- **Experiment Name**: 14-Dimension Generative Model Synthesis
- **Phase**: Phase 11
- **Date/Time**: 2026-08-08 23:11:00 UTC
- **Dataset**: All aggregated experimental outputs
- **Random Seed**: `42`
- **Output Files**: `experiments/final_model_comparison.csv`, `reports/final_model_comparison.md`
- **Status**: SUCCESS
- **Observations**: Diffusion wins overall for distribution similarity and downstream utility; CTGAN wins for cluster separation; VAE wins for ultra-fast sampling speed and domain validity.
- **Issues**: None.

---

## Log Entry 12: Phase 12 & 13 — Dashboard & Documentation
- **Experiment Name**: Streamlit Application & Root Documentation
- **Phase**: Phase 12 & 13
- **Date/Time**: 2026-08-08 23:14:00 UTC
- **Dataset**: Pre-computed experiment CSVs & processed datasets
- **Random Seed**: `42`
- **Output Files**: `app/app.py`, `app/style.css`, `README.md`
- **Status**: SUCCESS (Streamlit app live on `http://localhost:8501`).
- **Observations**: Zero model retraining at startup; loads all metrics via `@st.cache_data`.
- **Issues**: None.
