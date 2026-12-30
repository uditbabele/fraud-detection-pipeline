
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"

LOGISTIC_PATH = PROJECT_ROOT / "models" / "logistic_regression_baseline.npz"
RF_PATH = PROJECT_ROOT / "models" / "random_forest_full.joblib"
LIGHTGBM_PATH = PROJECT_ROOT / "models" / "lightgbm_full.joblib"

REPORT_DIR = PROJECT_ROOT / "data" / "reports"

# Keep the same feature order used during model training.
FEATURE_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "log_amount",
    "sender_balance_ratio",
    "receiver_balance_ratio",
    "amount_exceeds_sender_balance",
    "sender_balance_is_zero",
    "receiver_balance_is_zero",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

TARGET_COLUMN = "isFraud"
THRESHOLD = 0.5
CHUNK_SIZE = 250_000

def load_test_data():
    """
    Load only test rows from the processed dataset.

    The split file contains row positions, not transaction IDs.
    We sort those positions and select them while reading the CSV
    in chunks, avoiding loading the entire dataset into memory.
    """
    with np.load(SPLITS_PATH) as split_data:
        if "test" not in split_data.files:
            raise KeyError(
                f"'test' split missing. Available keys: {split_data.files}"
            )
        test_indices = np.sort(split_data["test"])

    selected_frames = []
    row_offset = 0

    for chunk in pd.read_csv(FEATURES_PATH, chunksize=CHUNK_SIZE):
        chunk_end = row_offset + len(chunk)

        # Identify test rows whose original positions fall in this chunk.
        left = np.searchsorted(test_indices, row_offset, side="left")
        right = np.searchsorted(test_indices, chunk_end, side="left")
        local_indices = test_indices[left:right] - row_offset

        if len(local_indices):
            selected_frames.append(chunk.iloc[local_indices])

        row_offset = chunk_end

    if not selected_frames:
        raise ValueError("No test rows were loaded. Check the split indices.")

    test_df = pd.concat(selected_frames, ignore_index=True)

    if len(test_df) != len(test_indices):
        raise ValueError(
            f"Expected {len(test_indices)} test rows, "
            f"but loaded {len(test_df)}."
        )

    missing = [
        col for col in FEATURE_COLUMNS + [TARGET_COLUMN]
        if col not in test_df.columns
    ]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int32)

    if not np.isfinite(X_test).all():
        raise ValueError("Test features contain NaN or infinite values.")

    if not np.isin(y_test, [0, 1]).all():
        raise ValueError("Target column must contain only 0 and 1.")

    return X_test, y_test

def sigmoid(values):
    """Convert raw Logistic Regression scores into values from 0 to 1."""
    values = np.clip(values, -500, 500)
    return 1.0 / (1.0 + np.exp(-values))

def predict_logistic_regression(X_test):
    """Load the saved NumPy Logistic Regression model and score test rows."""
    with np.load(LOGISTIC_PATH) as saved_model:
        weights = saved_model["weights"]
        bias = float(saved_model["bias"])
        means = saved_model["feature_means"]
        stds = saved_model["feature_stds"]
        saved_feature_names = saved_model["feature_names"].astype(str)

    if list(saved_feature_names) != FEATURE_COLUMNS:
        raise ValueError(
            "Logistic Regression feature order does not match "
            "FEATURE_COLUMNS. Check the saved model and feature pipeline."
        )

    if np.any(stds == 0):
        raise ValueError("Logistic Regression scaler contains zero standard deviation.")

    X_scaled = (X_test - means) / stds
    probabilities = sigmoid(X_scaled @ weights + bias)

    return probabilities

def calculate_metrics(model_name, y_true, probabilities, inference_seconds):
    """Calculate classification and ranking metrics at the common threshold."""
    predictions = (probabilities >= THRESHOLD).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    return {
        "model": model_name,
        "threshold": THRESHOLD,
        "test_transactions": int(len(y_true)),
        "actual_fraud": int(np.sum(y_true == 1)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "flagged_transactions": int(np.sum(predictions)),
        "inference_seconds": float(inference_seconds),
        "inference_rows_per_second": (
            float(len(y_true) / inference_seconds)
            if inference_seconds > 0 else None
        ),
    }

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DAY 12 - FINAL FRAUD MODEL EVALUATION")
    print("=" * 65)

    print("\nLoading untouched test data...")
    X_test, y_test = load_test_data()

    print(f"Test transactions: {len(y_test):,}")
    print(f"Actual fraud:      {int(y_test.sum()):,}")
    print(f"Legitimate:        {int((y_test == 0).sum()):,}")
    print(f"Fraud rate:        {y_test.mean() * 100:.6f}%")

    results = []

    # 1. NumPy Logistic Regression
    print("\n[1/3] Evaluating Logistic Regression...")
    start = time.perf_counter()
    logistic_probabilities = predict_logistic_regression(X_test)
    elapsed = time.perf_counter() - start

    results.append(
        calculate_metrics(
            "Logistic Regression",
            y_test,
            logistic_probabilities,
            elapsed,
        )
    )

    # 2. Random Forest
    print("[2/3] Evaluating Random Forest...")
    random_forest = joblib.load(RF_PATH)

    start = time.perf_counter()
    rf_probabilities = random_forest.predict_proba(X_test)[:, 1]
    elapsed = time.perf_counter() - start

    results.append(
        calculate_metrics(
            "Random Forest",
            y_test,
            rf_probabilities,
            elapsed,
        )
    )

    # 3. LightGBM
    print("[3/3] Evaluating LightGBM...")
    lightgbm_model = joblib.load(LIGHTGBM_PATH)

    start = time.perf_counter()
    lightgbm_probabilities = lightgbm_model.predict_proba(X_test)[:, 1]
    elapsed = time.perf_counter() - start

    results.append(
        calculate_metrics(
            "LightGBM",
            y_test,
            lightgbm_probabilities,
            elapsed,
        )
    )

    results_df = pd.DataFrame(results)

    csv_path = REPORT_DIR / "final_model_comparison.csv"
    json_path = REPORT_DIR / "final_model_comparison.json"

    results_df.to_csv(csv_path, index=False)

    report = {
        "evaluation": "untouched test split",
        "threshold": THRESHOLD,
        "test_transactions": int(len(y_test)),
        "actual_fraud": int(y_test.sum()),
        "models": results,
        "notes": [
            "All models were evaluated at the same threshold of 0.5.",
            "No threshold was selected or tuned using test data.",
            "Inference time is a local measurement and depends on hardware.",
            "PaySim is a synthetic dataset; results do not establish "
            "real-world fraud detection performance.",
        ],
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    display_columns = [
        "model",
        "precision",
        "recall",
        "f1_score",
        "average_precision",
        "roc_auc",
        "false_positives",
        "false_negatives",
        "inference_seconds",
    ]

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)
    print(results_df[display_columns].to_string(index=False))

    print(f"\nCSV report:  {csv_path}")
    print(f"JSON report: {json_path}")
    print("\nDay 12 evaluation completed.")

if __name__ == "__main__":
    main()