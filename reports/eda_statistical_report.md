# Exploratory Data Analysis & Statistical Baseline Report — Phase 2

This report establishes the empirical **"REAL DATA BASELINE"** for the **Synthetic Customer Intelligence Platform**. All analyses were conducted on the cleaned IBM Telco Customer Churn dataset (`data/processed/telco_churn_cleaned.csv`, 7,043 observations $\times$ 20 variables).

Generative models (VAEs, GANs, Diffusion) trained in subsequent phases will be evaluated against the statistical properties, correlation structures, hypothesis test results, and cluster profiles documented herein.

---

## 1. Executive Summary & Purpose

Before generating synthetic data, we must establish how real customer data behaves across:
1. **Univariate Distributions**: Means, medians, variance, skewness, kurtosis, and entropy.
2. **Correlation Structures**: Linear ($r$), monotonic ($\rho$), and categorical ($V$).
3. **Statistical Group Differences**: $\chi^2$ independence tests and Mann-Whitney U rank tests.
4. **Sub-population Structure**: Unsupervised customer segmentation using PCA + KMeans.

---

## 2. Univariate Distribution Analysis

### 2.1 Numerical Variables
Summary statistics for continuous variables ($n = 7,043$):

| Variable | Mean | Median | Std Dev | Variance | Q25 | Q75 | IQR | Skewness | Kurtosis | Outliers (1.5x IQR) | Min | Max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `tenure` | 32.37 | 29.00 | 24.56 | 603.17 | 9.00 | 55.00 | 46.00 | +0.2395 | -1.3874 | 0 | 0.00 | 72.00 |
| `MonthlyCharges` | $64.76 | $70.35 | $30.09 | 905.41 | $35.50 | $89.85 | $54.35 | -0.2205 | -1.2573 | 0 | $18.25 | $118.75 |
| `TotalCharges` | $2,279.73 | $1,394.55 | $2,266.79 | 5,138,357 | $398.55 | $3,786.60 | $3,388.05 | +0.9632 | -0.2286 | 0 | $0.00 | $8,684.80 |

#### Empirical Takeaways:
- **`tenure` (Bi-modal U-shaped distribution)**: Kurtosis of $-1.3874$ reflects a heavily bi-modal density distribution with spikes at short tenure ($1$ month) and long tenure ($72$ months). Generative neural networks assuming a standard unimodal Gaussian prior will struggle to capture this bi-modality without multi-component latent modeling.
- **`MonthlyCharges` (Multi-modal)**: Negative kurtosis ($-1.2573$) caused by a distinct low-tier spike around $\$20.00$ (basic phone service) and a broad high-tier distribution between $\$70.00$ and $\$110.00$ (fiber optic + streaming add-ons).
- **`TotalCharges` (Right-Skewed Ratio)**: Skewness of $+0.9632$ with mean ($\$2,279.73$) substantially exceeding median ($\$1,394.55$). Strongly right-skewed.

---

### 2.2 Categorical Variables & Information Entropy
Diversity assessed via Shannon Entropy ($H(X) = -\sum p(x) \log_2 p(x)$):

| Categorical Feature | Cardinality ($k$) | Shannon Entropy (bits) | Dominant Category | Dominant Proportion (%) |
|---|---|---|---|---|
| `PaymentMethod` | 4 | **1.9732** | Electronic check | 33.58% |
| `StreamingMovies` | 3 | **1.5373** | No | 39.54% |
| `StreamingTV` | 3 | **1.5372** | No | 39.90% |
| `OnlineBackup` | 3 | **1.5293** | No | 43.84% |
| `InternetService` | 3 | **1.5289** | Fiber optic | 43.96% |
| `DeviceProtection` | 3 | **1.5289** | No | 43.94% |
| `TechSupport` | 3 | **1.4990** | No | 49.31% |
| `OnlineSecurity` | 3 | **1.4963** | No | 49.67% |
| `Contract` | 3 | **1.4409** | Month-to-month | 55.02% |
| `MultipleLines` | 3 | **1.3592** | No | 48.13% |
| `gender` | 2 | **0.9999** | Male | 50.48% |
| `Partner` | 2 | **0.9992** | No | 51.70% |
| `PaperlessBilling` | 2 | **0.9753** | Yes | 59.22% |
| `Dependents` | 2 | **0.8808** | No | 70.04% |
| `SeniorCitizen` | 2 | **0.6394** | 0 (Non-senior) | 83.79% |
| `PhoneService` | 2 | **0.4589** | Yes | 90.32% |

---

## 3. Correlation Analysis & Feature Interactions

### 3.1 Continuous Feature Correlations (Pearson $r$ vs Spearman $\rho$)

| Feature Pair | Pearson Correlation ($r$) | Spearman Rank ($\rho$) | Relationship Type |
|---|---|---|---|
| `tenure` $\leftrightarrow$ `TotalCharges` | **+0.8259** | **+0.8892** | Strong Non-Linear Monotonic |
| `MonthlyCharges` $\leftrightarrow$ `TotalCharges` | **+0.6511** | **+0.6382** | Moderate Linear Monotonic |
| `tenure` $\leftrightarrow$ `MonthlyCharges` | **+0.2479** | **+0.2764** | Weak Linear Monotonic |

#### Domain Insight:
$TotalCharges$ is a non-linear composite product of $tenure \times MonthlyCharges$. Spearman rank ($\rho = 0.8892$) exceeds Pearson ($r = 0.8259$) due to compound accumulation over time. Generative models must preserve this multiplicative joint manifold.

---

### 3.2 Categorical Association Matrix (Cramér's V)

Top categorical feature associations measured by Cramér's V ($V \in [0, 1]$):

1. `InternetService` $\leftrightarrow$ `OnlineSecurity` / `TechSupport` / `DeviceProtection` / `StreamingTV`: **$V = 0.720 - 0.781$** (Strict structural constraint: `"No internet service"` forces `"No internet service"` across all 6 add-on features).
2. `Contract` $\leftrightarrow$ `tenure` (binned): **$V = 0.628$** (Customers on 2-Year contracts stay significantly longer).
3. `Partner` $\leftrightarrow$ `Dependents`: **$V = 0.452$** (Domestic partners are more likely to have dependents).

---

## 4. Target Analysis & Statistical Hypothesis Testing

### 4.1 Categorical Drivers of Churn ($\chi^2$ Test of Independence)

| Rank | Categorical Feature | Chi-Square ($\chi^2$) | $p$-value | Degrees of Freedom | Cramér's V ($V$) | Statistical Significance ($\alpha=0.05$) |
|---|---|---|---|---|---|---|
| 1 | `Contract` | **1,184.60** | $< 0.0001$ | 2 | **0.4098** | **Statistically Significant** |
| 2 | `OnlineSecurity` | **850.00** | $< 0.0001$ | 2 | **0.3470** | **Statistically Significant** |
| 3 | `TechSupport` | **828.20** | $< 0.0001$ | 2 | **0.3425** | **Statistically Significant** |
| 4 | `InternetService` | **732.31** | $< 0.0001$ | 2 | **0.3220** | **Statistically Significant** |
| 5 | `PaymentMethod` | **648.14** | $< 0.0001$ | 3 | **0.3027** | **Statistically Significant** |
| 6 | `OnlineBackup` | **601.81** | $< 0.0001$ | 2 | **0.2919** | **Statistically Significant** |
| 7 | `DeviceProtection` | **558.42** | $< 0.0001$ | 2 | **0.2811** | **Statistically Significant** |
| 8 | `StreamingMovies` | **375.66** | $< 0.0001$ | 2 | **0.2304** | **Statistically Significant** |
| 9 | `StreamingTV` | **374.20** | $< 0.0001$ | 2 | **0.2299** | **Statistically Significant** |
| 10 | `PaperlessBilling` | **258.28** | $< 0.0001$ | 1 | **0.1911** | **Statistically Significant** |
| 11 | `Dependents` | **189.13** | $< 0.0001$ | 1 | **0.1634** | **Statistically Significant** |
| 12 | `SeniorCitizen` | **159.43** | $< 0.0001$ | 1 | **0.1500** | **Statistically Significant** |
| 13 | `Partner` | **158.73** | $< 0.0001$ | 1 | **0.1497** | **Statistically Significant** |
| 14 | `MultipleLines` | **11.33** | $0.0035$ | 2 | **0.0364** | **Statistically Significant** |
| 15 | `PhoneService` | **0.915** | $0.3388$ | 1 | **0.0000** | **Not Significant** |
| 16 | `gender` | **0.484** | $0.4866$ | 1 | **0.0000** | **Not Significant** |

#### Crucial Findings:
- `Contract` is the single strongest categorical predictor ($V = 0.4098$). Month-to-month customers exhibit a **42.71% churn rate**, compared to **2.83%** for 2-Year contracts.
- `gender` ($p = 0.4866$) and `PhoneService` ($p = 0.3388$) have **NO statistically significant association** with churn. Synthetic datasets must not artificially invent a strong pseudo-relationship between gender/phone service and churn.

---

### 4.2 Continuous Drivers of Churn (Mann-Whitney U Rank Test)

| Feature | Mann-Whitney U | $p$-value | Mean (Retained, $y=0$) | Mean (Churned, $y=1$) | Cohen's $d$ Effect Size | Effect Size Magnitude |
|---|---|---|---|---|---|---|
| `tenure` | **7,154,668.0** | $< 0.0001$ | 37.57 months | 17.98 months | **-0.8522** | **Large Effect** |
| `MonthlyCharges` | **3,667,080.5** | $< 0.0001$ | $61.27 | $74.44 | **+0.4463** | **Medium Effect** |
| `TotalCharges` | **6,288,982.0** | $< 0.0001$ | $2,549.91 | $1,531.80 | **-0.4582** | **Medium Effect** |

---

## 5. Unsupervised Customer Segmentation Baseline

### 5.1 Dimensionality Reduction & Cluster Diagnostics
- Preprocessed Feature Space: 30 features (3 standardized continuous + 27 one-hot categorical).
- **PCA**: 14 components capture **91.37%** cumulative explained variance.
- **KMeans Diagnostic Sweep ($k=2 \dots 8$)**:
  - $k=2$: Inertia = 36,844.28, Silhouette = 0.3250
  - $k=3$: Inertia = 25,845.25, Silhouette = 0.3135
  - $k=4$: Inertia = 23,332.03, Silhouette = 0.2514
  - $k=5$: Inertia = 21,649.91, Silhouette = 0.2269

**Optimal Selection**: $k = 4$ offers the best trade-off between inertia elbow inflection and business interpretability.

---

### 5.2 Customer Cluster Profiles ($k = 4$)

| Cluster ID | Segment Name | Size ($n$) | Population Share | Mean Tenure | Mean Monthly Charges | Mean Total Charges | Dominant Contract | Dominant Internet | Churn Rate (%) | Risk Level |
|---|---|---|---|---|---|---|---|---|---|---|
| **Cluster 0** | **High-Risk Digital Churners** | 1,880 | 26.69% | 14.64 mos | $84.31 | $1,261.79 | Month-to-month | Fiber optic | **56.00%** | **CRITICAL RISK** |
| **Cluster 1** | **Budget Voice / Low-Cost Retained** | 1,526 | 21.67% | 30.55 mos | $21.08 | $662.60 | Month-to-month | No internet | **7.00%** | **LOW RISK** |
| **Cluster 2** | **Mid-Tier Transition Segment** | 1,609 | 22.84% | 20.56 mos | $50.25 | $1,055.99 | Month-to-month | DSL | **26.00%** | **MODERATE RISK** |
| **Cluster 3** | **High-Value Enterprise Loyalists** | 2,028 | 28.80% | 59.56 mos | $91.02 | $5,411.14 | Two year | Fiber optic | **14.00%** | **LOW RISK** |

---

## 6. Implications & Guidelines for Generative AI Modeling

When we train VAEs, GANs/CTGAN, and Diffusion models in Phases 4–6, synthetic datasets will be benchmarked against this **Real Data Baseline**:

1. **Bi-modal `tenure` Distribution**: Synthetic data generators must reproduce the U-shaped tenure spikes at 1 and 72 months without smoothing them into a single Gaussian mean.
2. **Conditional Categorical Constraints**: Generative models must learn that `InternetService == "No"` strictly dictates `"No internet service"` across all 6 add-on columns. Violating this rule creates impossible synthetic rows.
3. **Multiplicative Non-Linearity**: $TotalCharges \approx tenure \times MonthlyCharges$ must be preserved ($r \ge 0.80$, $\rho \ge 0.85$).
4. **Cluster Stability**: Synthetic datasets passed through the same PCA + KMeans pipeline must reproduce the 4 distinct customer personas with matching cluster proportions and churn rates.
5. **Zero Gender/Phone Service Bias**: Gender ($p = 0.487$) and Phone Service ($p = 0.339$) must remain unassociated with churn in synthetic samples.
