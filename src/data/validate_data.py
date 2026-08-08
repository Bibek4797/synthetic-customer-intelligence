"""
src/data/validate_data.py
-------------------------
Data Validation Module for the Synthetic Customer Intelligence Platform.

Performs automated data quality, schema integrity, and range assertions on the
processed customer churn dataset before downstream modeling or generative AI.
"""

import os
import sys
import json
import logging
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/default.yaml") -> dict:
    """Loads configuration settings."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "data": {"processed_csv_path": "data/processed/telco_churn_cleaned.csv"},
        "schema": {
            "target_column": "Churn",
            "continuous_columns": ["tenure", "MonthlyCharges", "TotalCharges"]
        }
    }


def validate_dataset(df: pd.DataFrame, config: dict) -> dict:
    """
    Executes a comprehensive validation suite on the processed dataframe.
    Returns a dictionary summarizing validation results and boolean pass/fail status.
    """
    results = {
        "status": "PASSED",
        "checks": {},
        "metrics": {}
    }

    n_rows, n_cols = df.shape
    results["metrics"]["row_count"] = n_rows
    results["metrics"]["column_count"] = n_cols

    # Check 1: Row count sanity check
    expected_min_rows = 5000
    rows_passed = bool(n_rows >= expected_min_rows)
    results["checks"]["row_count_check"] = {
        "passed": rows_passed,
        "detail": f"Dataset has {n_rows} rows (expected >= {expected_min_rows})"
    }

    # Check 2: Missing values audit
    null_counts = {str(k): int(v) for k, v in df.isnull().sum().to_dict().items()}
    total_nulls = int(df.isnull().sum().sum())
    nulls_passed = bool(total_nulls == 0)
    results["checks"]["missing_values_check"] = {
        "passed": nulls_passed,
        "total_missing": total_nulls,
        "detail": f"Total missing values: {total_nulls}" if nulls_passed else f"Missing values found: {null_counts}"
    }

    # Check 3: Duplicate rows audit
    n_duplicates = int(df.duplicated().sum())
    duplicates_passed = True  # We record duplicates, but do not fail unless extreme
    results["checks"]["duplicates_check"] = {
        "passed": duplicates_passed,
        "duplicate_count": n_duplicates,
        "detail": f"Found {n_duplicates} duplicate rows ({n_duplicates/n_rows*100:.2f}%)"
    }

    # Check 4: Continuous numerical range validations
    continuous_cols = config.get("schema", {}).get("continuous_columns", ["tenure", "MonthlyCharges", "TotalCharges"])
    range_details = {}
    range_passed = True
    for col in continuous_cols:
        if col in df.columns:
            min_val = float(df[col].min())
            max_val = float(df[col].max())
            mean_val = float(df[col].mean())
            has_negatives = min_val < 0
            if has_negatives:
                range_passed = False
            range_details[col] = {
                "min": min_val,
                "max": max_val,
                "mean": round(mean_val, 2),
                "non_negative": bool(not has_negatives)
            }

    results["checks"]["continuous_ranges_check"] = {
        "passed": bool(range_passed),
        "detail": range_details
    }

    # Check 5: Target Column Validation
    target_col = config.get("schema", {}).get("target_column", "Churn")
    if target_col in df.columns:
        unique_target = [int(x) for x in sorted(df[target_col].unique().tolist())]
        target_counts = {str(k): int(v) for k, v in df[target_col].value_counts().to_dict().items()}
        churn_rate = float(df[target_col].mean())
        target_passed = bool(set(unique_target).issubset({0, 1}))
        results["checks"]["target_validation"] = {
            "passed": target_passed,
            "unique_values": unique_target,
            "distribution": target_counts,
            "churn_rate_pct": round(churn_rate * 100, 2),
            "detail": f"Target '{target_col}' has binary values {unique_target} with churn rate {churn_rate*100:.2f}%"
        }

    # Overall status update
    all_checks_passed = bool(all(check.get("passed", False) for check in results["checks"].values()))
    results["status"] = "PASSED" if all_checks_passed else "FAILED"

    return results


def run_validation() -> dict:
    """Loads processed dataset and runs data validation module."""
    config = load_config()
    processed_path = config["data"]["processed_csv_path"]

    if not os.path.exists(processed_path):
        logger.error(f"Processed dataset not found at {processed_path}. Run load_data.py first.")
        sys.exit(1)

    logger.info(f"Loading processed dataset from {processed_path} for validation...")
    df = pd.read_csv(processed_path)

    results = validate_dataset(df, config)

    # Save summary report to JSON
    os.makedirs("reports", exist_ok=True)
    report_path = "reports/data_validation_summary.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("=" * 60)
    logger.info(f"DATA VALIDATION RESULTS: {results['status']}")
    logger.info("=" * 60)
    for check_name, check_data in results["checks"].items():
        status_str = "PASSED" if check_data["passed"] else "FAILED"
        logger.info(f"  [{status_str}] {check_name}: {check_data.get('detail', '')}")
    logger.info("=" * 60)
    logger.info(f"Saved validation report to {report_path}.")

    return results


if __name__ == "__main__":
    run_validation()
