"""
src/downstream/predict.py
-------------------------
Baseline Customer Analytics Modeling Pipeline.

Trains, evaluates, and interprets baseline classification models on real customer data:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. HistGradientBoosting Classifier

Enforces strict leak-free preprocessing using scikit-learn Pipelines and
evaluates performance using comprehensive classification metrics (ROC-AUC, PR-AUC, F1, Recall).
"""

import os
import sys
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.inspection import permutation_importance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def build_preprocessor(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """Builds a scikit-learn ColumnTransformer for scaling and encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
        ]
    )


def get_models(seed: int = 42) -> dict:
    """Returns dictionary of baseline classification estimators."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=seed, class_weight="balanced"
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, random_state=seed, class_weight="balanced"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=8, random_state=seed, class_weight="balanced", n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, max_depth=6, random_state=seed, class_weight="balanced"
        )
    }


def evaluate_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series, model_name: str, seed: int = 42) -> dict:
    """
    Fits pipeline on training data, performs 5-fold Stratified CV,
    evaluates held-out test predictions, and returns metric dictionary.
    """
    logger.info(f"Training {model_name}...")
    
    # 5-Fold Stratified Cross-Validation on Train
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_validate(
        pipeline, X_train, y_train, cv=cv,
        scoring=["roc_auc", "f1", "recall"], n_jobs=-1
    )
    
    # Fit on full training set
    pipeline.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else y_pred
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    cv_roc_auc_mean = float(np.mean(cv_scores["test_roc_auc"]))
    cv_roc_auc_std = float(np.std(cv_scores["test_roc_auc"]))
    cv_f1_mean = float(np.mean(cv_scores["test_f1"]))
    
    logger.info(f"Finished {model_name} -> Test ROC-AUC: {roc_auc:.4f}, Test F1: {f1:.4f}, Test Recall: {rec:.4f}")
    
    return {
        "model_name": model_name,
        "cv_roc_auc_mean": round(cv_roc_auc_mean, 4),
        "cv_roc_auc_std": round(cv_roc_auc_std, 4),
        "cv_f1_mean": round(cv_f1_mean, 4),
        "test_accuracy": round(float(acc), 4),
        "test_precision": round(float(prec), 4),
        "test_recall": round(float(rec), 4),
        "test_f1": round(float(f1), 4),
        "test_roc_auc": round(float(roc_auc), 4),
        "test_pr_auc": round(float(pr_auc), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


def run_baseline_pipeline(data_path: str = "data/processed/telco_churn_cleaned.csv",
                          seed: int = 42) -> tuple:
    """Runs the full downstream baseline training & evaluation pipeline."""
    df = pd.read_csv(data_path)
    
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in df.columns if c not in num_cols + ["Churn"]]
    
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    
    # 80/20 Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    logger.info(f"Data split complete: Train shape {X_train.shape}, Test shape {X_test.shape}")
    
    preprocessor = build_preprocessor(num_cols, cat_cols)
    models = get_models(seed=seed)
    
    results = []
    trained_pipelines = {}
    
    os.makedirs("experiments/baseline_models", exist_ok=True)
    
    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])
        
        metrics = evaluate_model(pipe, X_train, y_train, X_test, y_test, model_name=name, seed=seed)
        results.append(metrics)
        trained_pipelines[name] = pipe
        
        # Save pipeline binary
        model_path = f"experiments/baseline_models/{name.lower()}_baseline.joblib"
        joblib.dump(pipe, model_path)
        logger.info(f"Saved trained pipeline binary to {model_path}")
        
    results_df = pd.DataFrame(results)
    results_csv_path = "experiments/baseline_results.csv"
    results_df.to_csv(results_csv_path, index=False)
    logger.info(f"Saved baseline results summary to {results_csv_path}")
    
    return results_df, trained_pipelines, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    run_baseline_pipeline()
