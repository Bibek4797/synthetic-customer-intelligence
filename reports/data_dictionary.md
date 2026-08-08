# Data Dictionary — IBM Telco Customer Churn Dataset

This document provides a comprehensive data dictionary for the **IBM Telco Customer Churn dataset** used in the Synthetic Customer Intelligence Platform.

---

## Overview

- **Unit of Observation**: A single telecom subscription customer account.
- **Total Observations**: 7,043 rows.
- **Total Raw Variables**: 21 columns (1 Identifier, 19 Features, 1 Target).
- **Total Processed Variables**: 20 columns (19 Features, 1 Target — `customerID` dropped).
- **Target Variable**: `Churn` (Binary: `1` = Churned, `0` = Retained).

---

## Variable Definitions & Schema

| # | Variable Name | Raw Type | Processed Type | Variable Category | Description | Allowed Values / Range | Null Count | Preprocessing & GenAI Handling Rule |
|---|---------------|----------|----------------|-------------------|-------------|------------------------|------------|-------------------------------------|
| 1 | `customerID` | `object` | *Dropped* | Identifier | Unique customer account ID | E.g. `7590-VHVEG` | 0 | **Dropped**: Unique string ID with zero predictive signal; dropped to prevent memorization & privacy leakage in VAE/GAN/Diffusion models. |
| 2 | `gender` | `object` | `object` / `string` | Categorical (Binary) | Customer gender identity | `Female`, `Male` | 0 | Whitespace stripped. Encoded via One-Hot or Binary Encoding in ML pipelines. |
| 3 | `SeniorCitizen` | `int64` | `int64` | Ordinal / Binary | Flag indicating if customer is $\ge 65$ years old | `0` (No), `1` (Yes) | 0 | Binary flag. Retained as numerical integer flag (0 or 1). |
| 4 | `Partner` | `object` | `object` | Categorical (Binary) | Whether customer has a domestic partner | `No`, `Yes` | 0 | Whitespace stripped. Encoded to binary indicator. |
| 5 | `Dependents` | `object` | `object` | Categorical (Binary) | Whether customer has financially dependent family | `No`, `Yes` | 0 | Whitespace stripped. Encoded to binary indicator. |
| 6 | `tenure` | `int64` | `float64` / `int64` | Continuous (Ratio) | Total number of months customer has stayed with company | `0` to `72` months | 0 | Bounded continuous feature. Scaled via MinMaxScaler for neural network inputs. |
| 7 | `PhoneService` | `object` | `object` | Categorical (Binary) | Whether customer subscribes to home phone service | `No`, `Yes` | 0 | Whitespace stripped. One-hot / binary encoded. |
| 8 | `MultipleLines` | `object` | `object` | Categorical (Nominal) | Multiple phone line subscription status | `No`, `Yes`, `No phone service` | 0 | Nominal categorical with structural dependency (`No phone service` implies `PhoneService == No`). |
| 9 | `InternetService` | `object` | `object` | Categorical (Nominal) | Internet service connection technology | `DSL`, `Fiber optic`, `No` | 0 | Key service tier variable. Fiber optic customers display significantly higher churn rates. |
| 10 | `OnlineSecurity` | `object` | `object` | Categorical (Nominal) | Add-on security service subscription | `No`, `Yes`, `No internet service` | 0 | Add-on feature. Conditional category dependent on `InternetService`. |
| 11 | `OnlineBackup` | `object` | `object` | Categorical (Nominal) | Add-on cloud storage backup service | `No`, `Yes`, `No internet service` | 0 | Add-on feature dependent on `InternetService`. |
| 12 | `DeviceProtection` | `object` | `object` | Categorical (Nominal) | Tech hardware protection plan subscription | `No`, `Yes`, `No internet service` | 0 | Add-on feature dependent on `InternetService`. |
| 13 | `TechSupport` | `object` | `object` | Categorical (Nominal) | Priority tech support service subscription | `No`, `Yes`, `No internet service` | 0 | Premium support service. Strong inverse correlation with churn. |
| 14 | `StreamingTV` | `object` | `object` | Categorical (Nominal) | Digital TV streaming service | `No`, `Yes`, `No internet service` | 0 | High-bandwidth add-on feature. |
| 15 | `StreamingMovies` | `object` | `object` | Categorical (Nominal) | Movie streaming subscription service | `No`, `Yes`, `No internet service` | 0 | High-bandwidth add-on feature. |
| 16 | `Contract` | `object` | `object` | Ordinal | Billing contract type/duration | `Month-to-month`, `One year`, `Two year` | 0 | Strongest predictor of retention. Ordinal relationship: Month-to-month < 1-Year < 2-Year. |
| 17 | `PaperlessBilling` | `object` | `object` | Categorical (Binary) | Electronic billing preference | `No`, `Yes` | 0 | Whitespace stripped. Binary encoded. |
| 18 | `PaymentMethod` | `object` | `object` | Categorical (Nominal) | Automated vs manual payment channel | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` | 0 | 4 nominal categories. `Electronic check` exhibits abnormally high churn. |
| 19 | `MonthlyCharges` | `float64` | `float64` | Continuous (Ratio) | Current monthly recurring bill amount ($) | `$18.25` to `$118.75` | 0 | Continuous monetary feature. Scaled to $[0, 1]$ or standardized for GenAI models. |
| 20 | `TotalCharges` | `object` | `float64` | Continuous (Ratio) | Cumulative total billing amount ($) across tenure | `$0.00` to `$8684.80` | 11 (Fixed) | Raw whitespace strings (`" "`) for 11 zero-tenure rows converted to `float64` and imputed with `0.0`. |
| 21 | `Churn` | `object` | `int64` | Target (Binary) | Whether customer left provider within past month | Raw: `No`/`Yes`<br>Processed: `0`/`1` | 0 | Binary target variable (`1` = Churned, `0` = Retained). Class imbalance: 26.54% Churners. |

---

## Feature Groupings & Type Classifications

### 1. Continuous Features (3)
- `tenure` (integer months, range 0–72)
- `MonthlyCharges` (float currency, range 18.25–118.75)
- `TotalCharges` (float currency, range 0.00–8684.80)

*Relation*: Mathematically, $TotalCharges \approx tenure \times MonthlyCharges$. Generative models must preserve this non-linear interaction structure.

### 2. Ordinal Features (2)
- `Contract` (`Month-to-month` < `One year` < `Two year`)
- `SeniorCitizen` (`0` < `1`)

### 3. Categorical Features (Nominal / Binary) (14)
- Binary (5): `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`
- Multi-category Nominal with structural constraints (8): `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- Multi-category Nominal without constraints (1): `PaymentMethod`
