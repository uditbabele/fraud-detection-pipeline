
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_full.joblib"

REPORT_DIR = PROJECT_ROOT / "data" / "reports"
METRICS_PATH = REPORT_DIR / "lightgbm_threshold_metrics.csv"
SUMMARY_PATH = REPORT_DIR / "lightgbm_threshold_summary.json"

TARGET_COLUMN = "isFraud"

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

CHUNK_SIZE = 100_000


def load_validation_data():
    """Load only validation rows using the saved dataset indices."""

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Features file not found: {FEATURES_PATH}")

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Split file not found: {SPLIT_PATH}")

    with np.load(SPLIT_PATH) as split_data:
        validation_indices = split_data["validation"]

    validation_indices = np.sort(validation_indices)

    selected_indices = set(validation_indices.tolist())

    X_parts = []
    y_parts = []
    current_index = 0

    for chunk in pd.read_csv(FEATURES_PATH, chunksize=CHUNK_SIZE):
        chunk_end = current_index + len(chunk)

        mask = np.array([
            index in selected_indices
            for index in range(current_index, chunk_end)
        ])

        if mask.any():
            selected_rows = chunk.loc[mask]

            X_parts.append(selected_rows[FEATURE_COLUMNS])
            y_parts.append(selected_rows[TARGET_COLUMN])

        current_index = chunk_end

    if not X_parts:
        raise ValueError("No validation records were loaded.")

    X_validation = pd.concat(X_parts, ignore_index=True)
    y_validation = pd.concat(y_parts, ignore_index=True)

    if len(X_validation) != len(validation_indices):
        raise ValueError(
            "Validation row count does not match saved split indices."
        )

    return X_validation, y_validation


def calculate_metrics(y_true, probabilities, threshold):
    """Calculate classification metrics for one threshold."""

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities)

    predictions = (probabilities >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (predictions == 1)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))
    tn = int(np.sum((y_true == 0) & (predictions == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    fpr = fp / (fp + tn) if fp + tn else 0.0

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fpr),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "flagged_transactions": tp + fp,
    }


def select_threshold(results, minimum_recall):
    """Select highest precision, then recall, then lowest threshold."""

    eligible = [
        row for row in results
        if row["recall"] >= minimum_recall
    ]

    if not eligible:
        return None

    return max(
        eligible,
        key=lambda row: (
            row["precision"],
            row["recall"],
            -row["threshold"],
        ),
    )


def evaluate_thresholds(y_true, probabilities):
    """Evaluate thresholds from 0.01 through 0.99."""

    results = []

    for threshold in np.arange(0.01, 1.00, 0.01):
        threshold = round(float(threshold), 2)

        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold,
        )

        results.append(metrics)

    return results


def main():
    start_time = time.time()

    print("=" * 65)
    print("DAY 11 - LIGHTGBM THRESHOLD OPTIMIZATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("\nLoading trained LightGBM model...")
    model = joblib.load(MODEL_PATH)

    print("\nLoading validation data...")
    X_validation, y_validation = load_validation_data()

    print(f"Validation shape: {X_validation.shape}")
    print(f"Validation fraud: {int(y_validation.sum())}")

    print("\nGenerating fraud probabilities...")
    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nCalculating average precision...")
    average_precision = average_precision_score(
        y_validation,
        probabilities,
    )

    print("\nEvaluating thresholds...")
    results = evaluate_thresholds(y_validation, probabilities)

    best_99 = select_threshold(results, 0.99)
    best_95 = select_threshold(results, 0.95)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(METRICS_PATH, index=False)

    training_seconds = round(time.time() - start_time, 2)

    summary = {
        "model": "LightGBM",
        "validation_rows": int(len(y_validation)),
        "validation_fraud": int(y_validation.sum()),
        "average_precision": float(average_precision),
        "threshold_count": len(results),
        "best_threshold_recall_99": best_99,
        "best_threshold_recall_95": best_95,
        "evaluation_seconds": training_seconds,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("LIGHTGBM THRESHOLD OPTIMIZATION RESULTS")
    print("=" * 65)

    print(f"Average precision: {average_precision:.6f}")

    print("\nBest threshold with recall >= 99%:")
    print(best_99)

    print("\nBest threshold with recall >= 95%:")
    print(best_95)

    print("\nSaved reports:")
    print(f"CSV: {METRICS_PATH}")
    print(f"JSON: {SUMMARY_PATH}")

    print(f"\nEvaluation completed in {training_seconds} seconds.")


if __name__ == "__main__":
    main()
