"""
src/data/load_data.py
---------------------
Data Ingestion Pipeline for the Synthetic Customer Intelligence Platform.

This script executes Phase 1 Data Ingestion & Preprocessing:
1. Downloads the raw IBM Telco Customer Churn dataset into `data/raw/`.
2. Reads the raw CSV and audits structural metadata.
3. Applies a reproducible, deterministic cleaning and transformation pipeline.
4. Explains each transformation step for educational clarity (GenAI context).
5. Exports the cleaned dataset to `data/processed/` in CSV and Parquet formats.
"""

import os
import sys
import logging
import urllib.request
import pandas as pd
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/default.yaml") -> dict:
    """Loads project configuration settings from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    else:
        logger.warning(f"Config file {config_path} not found. Falling back to defaults.")
        return {
            "data": {
                "raw_url": "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv",
                "raw_path": "data/raw/telco_churn.csv",
                "processed_csv_path": "data/processed/telco_churn_cleaned.csv",
                "processed_parquet_path": "data/processed/telco_churn_cleaned.parquet",
            },
            "schema": {
                "id_column": "customerID",
                "target_column": "Churn"
            }
        }


def download_raw_data(raw_url: str, raw_path: str) -> None:
    """
    Downloads raw dataset from source URL if it does not already exist locally.

    Educational Note:
    - Raw data is stored immutably under data/raw/.
    - Never modify raw files in-place to ensure auditability and end-to-end reproducibility.
    """
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if not os.path.exists(raw_path):
        logger.info(f"Downloading raw dataset from {raw_url} ...")
        urllib.request.urlretrieve(raw_url, raw_path)
        logger.info(f"Raw dataset downloaded successfully and saved to {raw_path}.")
    else:
        logger.info(f"Raw dataset already present at {raw_path}. Skipping download.")


def clean_telecom_data(raw_df: pd.DataFrame, id_col: str = "customerID", target_col: str = "Churn") -> pd.DataFrame:
    """
    Applies reproducible preprocessing transformations to the raw DataFrame.

    Step-by-step Transformation Rationale:
    --------------------------------------
    1. Whitespace Stripping:
       - What: Strips leading/trailing spaces from column headers and string values.
       - Why: Prevents subtle categorical mismatch bugs (e.g., ' Month-to-month' vs 'Month-to-month').
       - Generative AI Impact: Prevents creating artificial extra categorical states in one-hot vectors.

    2. TotalCharges Type Conversion & Missing Value Imputation:
       - What: Converts TotalCharges from string to numeric float. Replaces blank spaces (" ") with NaN,
               then imputes NaN with 0.0.
       - Why: Blank space strings occur exclusively when tenure == 0 (new customers who haven't completed
              a billing cycle). Imputing 0.0 reflects true total financial transaction history.
       - What Could Go Wrong: Coercing spaces without domain investigation leads to blindly dropping rows,
                              artificially reducing sample size and introducing selection bias.
       - Generative AI Impact: Generative neural networks (VAEs, GANs, Diffusion) require strict floating-point
                               tensors. Unhandled string columns crash tensor conversions.

    3. Target Binary Encoding:
       - What: Maps 'Yes' -> 1, 'No' -> 0 in the 'Churn' column.
       - Why: Standard binary numeric representation required for classification models and loss functions.
       - Generative AI Impact: Enables Bernoulli/BCE loss formulation or joint continuous-categorical modeling.

    4. Drop Identifier Column (`customerID`):
       - What: Removes primary key 'customerID' from the modeling DataFrame.
       - Why: Customer IDs are unique random alphanumeric strings with zero predictive signal.
       - Generative AI Impact: Including unique IDs in synthetic data generation risks severe memorization,
                               overfitting, and severe privacy leaks (re-identification attacks).
    """
    logger.info("Executing reproducible cleaning pipeline...")
    df = raw_df.copy()

    # Step 1: Strip whitespaces from column names
    df.columns = df.columns.str.strip()

    # Strip whitespaces from string columns
    string_cols = df.select_dtypes(include=["object"]).columns
    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()

    # Step 2: Fix TotalCharges (convert whitespace strings to numeric, fill tenure=0 with 0.0)
    if "TotalCharges" in df.columns:
        # Identify empty string rows before coercion for logging
        empty_mask = df["TotalCharges"] == ""
        num_empty = empty_mask.sum()
        if num_empty > 0:
            logger.info(f"Found {num_empty} rows where TotalCharges is empty/whitespace. Inspecting tenure for these rows...")
            tenure_empty = df.loc[empty_mask, "tenure"].tolist()
            logger.info(f"Tenure values for empty TotalCharges rows: {set(tenure_empty)}")
            
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        # Impute tenure == 0 TotalCharges with 0.0
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
        logger.info(f"TotalCharges successfully converted to float. Imputed {num_empty} NaNs with 0.0.")

    # Step 3: Map Target Column to Binary (1/0)
    if target_col in df.columns:
        if df[target_col].dtype == object or df[target_col].dtype == str:
            df[target_col] = df[target_col].map({"Yes": 1, "No": 0})
            logger.info(f"Target column '{target_col}' encoded: 'Yes' -> 1, 'No' -> 0.")

    # Step 4: Drop customer ID column for modeling dataframe
    if id_col in df.columns:
        df = df.drop(columns=[id_col])
        logger.info(f"Dropped identifier column '{id_col}' from feature matrix to prevent ID leakage.")

    return df


def run_pipeline() -> pd.DataFrame:
    """Runs the complete ingestion and preprocessing pipeline."""
    config = load_config()
    raw_url = config["data"]["raw_url"]
    raw_path = config["data"]["raw_path"]
    processed_csv_path = config["data"]["processed_csv_path"]
    processed_parquet_path = config["data"]["processed_parquet_path"]
    id_col = config["schema"]["id_column"]
    target_col = config["schema"]["target_column"]

    # 1. Download
    download_raw_data(raw_url, raw_path)

    # 2. Read Raw Data
    logger.info(f"Loading raw data from {raw_path}...")
    raw_df = pd.read_csv(raw_path)
    logger.info(f"Raw data dimensions: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns.")

    # 3. Clean & Preprocess
    cleaned_df = clean_telecom_data(raw_df, id_col=id_col, target_col=target_col)

    # 4. Save Processed Datasets
    os.makedirs(os.path.dirname(processed_csv_path), exist_ok=True)
    cleaned_df.to_csv(processed_csv_path, index=False)
    cleaned_df.to_parquet(processed_parquet_path, index=False)
    logger.info(f"Saved processed dataset to CSV ({processed_csv_path}) and Parquet ({processed_parquet_path}).")
    logger.info(f"Final processed dataset dimensions: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} columns.")

    return cleaned_df


if __name__ == "__main__":
    run_pipeline()
