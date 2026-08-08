# Data Quality & Preprocessing Report — Phase 1

This report presents a thorough data quality evaluation and documents all preprocessing decisions for the **IBM Telco Customer Churn dataset** in the context of the **Synthetic Customer Intelligence Platform**.

---

## 1. Executive Summary & Dataset Overview

- **Raw Dimensions**: 7,043 observations $\times$ 21 variables.
- **Processed Dimensions**: 7,043 observations $\times$ 20 variables.
- **Ingestion Pipeline**: Executed via `src/data/load_data.py`.
- **Validation Pipeline**: Verified via `src/data/validate_data.py` (Status: **PASSED**).

---

## 2. Comprehensive Data Quality Audit

### 2.1 Missing Values Analysis
- **Finding**: Standard missing value indicators (`NaN`, `None`, `null`) were zero across all 21 columns in raw format.
- **Hidden Missingness**: A deeper string scan identified **11 rows** in the `TotalCharges` column containing empty whitespace strings (`" "`).
- **Domain Root-Cause**: Cross-tabulation revealed that all 11 rows had `tenure == 0`. These represent newly onboarded customers who have not yet completed a monthly billing cycle.
- **Resolution**: Rather than dropping these rows (which would introduce sample selection bias), `TotalCharges` was converted to continuous float64, and the 11 missing values were imputed with `0.0`.

### 2.2 Duplicate Rows Audit
- **Finding**: 0 duplicate rows existed when including `customerID`. After dropping `customerID`, **22 identical feature rows** (0.31% of dataset) were detected.
- **Domain Root-Cause**: In categorical customer datasets with bounded numerical values, identical profiles (e.g. Month-to-month contract, Fiber optic, $20.00 monthly charge, 1 month tenure) naturally recur.
- **Resolution**: Retained all 22 duplicate rows in the processed training data. Dropping naturally recurring customer profiles would distort real population density estimates needed by generative probability density estimators.

### 2.3 Data Types & Formatting Audit
- **Column Header Sanitation**: Stripped leading/trailing whitespace across column names.
- **Categorical Value Sanitation**: Stripped spaces across all categorical string entries.
- **Numeric Casting**: Converted `TotalCharges` from `object` string to `float64`.

### 2.4 Bounds & Anomaly Check
- `tenure`: Bounded in $[0, 72]$ months. Mean = 32.37 months. No negative values.
- `MonthlyCharges`: Bounded in $[\$18.25, \$118.75]$. Mean = $\$64.76$. No zero or negative values.
- `TotalCharges`: Bounded in $[\$0.00, \$8,684.80]$. Mean = $\$2,279.73$.
- All continuous ranges conform strictly to expected real-world billing boundaries.

### 2.5 Target Imbalance Analysis
- **Target Variable**: `Churn` (`1` = Churned, `0` = Retained).
- **Class Distribution**:
  - `0` (Retained): 5,174 customers (**73.46%**)
  - `1` (Churned): 1,869 customers (**26.54%**)
- **Imbalance Ratio**: Approximately $2.77 : 1$.
- **GenAI Implications**: Generative models (VAEs, GANs, Diffusion) trained on unweighted imbalanced data tend to mode-collapse or under-represent minority class features. Class-conditional generation or loss reweighting will be evaluated in generative phases.

### 2.6 Data Leakage & Suspicious Variable Audit
- **`customerID`**: Unique alphanumeric key (e.g., `7590-VHVEG`).
- **Leakage Risk**: High memorization risk. If passed into generative models, deep neural network encoders/generators can overfit to unique strings, creating privacy breaches and re-identification vulnerabilities.
- **Resolution**: Dropped from feature matrix in `src/data/load_data.py`.

---

## 3. Preprocessing Decisions Matrix (Educational Rationale)

| Transformation Step | What It Does | Why It Is Necessary | What Could Go Wrong | Impact on Generative Modeling (VAE/GAN/Diffusion) |
|---------------------|--------------|---------------------|---------------------|--------------------------------------------------|
| **1. Space String Coercion in `TotalCharges`** | Converts `" "` string entries to numeric `NaN`, then imputes `0.0`. | Ensures numeric feature completeness for customers with 0 tenure. | Dropping rows blindly loses new customer signal and biases tenure distribution. | PyTorch tensor inputs require clean float arrays. Unhandled strings cause runtime type crashes during matrix multiplication. |
| **2. Target Binary Encoding (`Yes`/`No` $\to$ `1`/`0`)** | Maps string labels `Yes` and `No` to numeric integers `1` and `0`. | Standardizes prediction target for binary classification and BCE loss functions. | Inconsistent label mapping across train/test splits creates catastrophic evaluation target mismatch. | Enables direct conditional VAE / CTGAN class-conditioning vectors $\mathbf{y} \in \{0, 1\}$. |
| **3. Dropping Primary Key (`customerID`)** | Strips arbitrary string primary key from feature table. | Removes zero-variance random identifiers. | Keeping `customerID` causes decision trees or deep nets to memorize row positions instead of learning true customer behaviors. | Prevents deep generative latent spaces from encoding individual customer identities (privacy protection). |
| **4. Preserving Natural Duplicate Profiles** | Keeps 22 identical customer attribute rows in dataset. | Preserves real empirical probability mass of high-density customer segments. | Deduplicating tabular datasets artificially flattens true density distribution functions. | Generative models learn probability density $p(\mathbf{x})$. Artificially altering sample frequency skews learned latent distributions. |

---

## 4. Summary of Verification & Next Steps

1. **Pipeline Execution**: Successfully ran `python -m src.data.load_data`.
2. **Schema & Range Integrity**: Passed all 5 checks in `python -m src.data.validate_data`.
3. **Dataset Dimensions**: Final dataset contains **7,043 rows $\times$ 20 columns**.
4. **Readiness for Phase 2**: The data is clean, validated, and documented, ready for Exploratory Data Analysis & Statistical Baseline analysis in Phase 2.
