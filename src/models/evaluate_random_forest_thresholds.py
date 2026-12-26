
from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_full.joblib"

REPORT_DIR = PROJECT_ROOT / "data" / "reports"
CSV_OUTPUT = REPORT_DIR / "random_forest_threshold_metrics.csv"
JSON_OUTPUT = REPORT_DIR / "random_forest_threshold_summary.json"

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


def load_validation_data(chunksize=200_000):
    """Load only validation rows from the feature CSV."""
    with np.load(SPLITS_PATH) as split_data:
        validation_indices = np.sort(
            split_data["validation"].astype(np.int64)
        )

    X = np.empty(
        (len(validation_indices), len(FEATURE_COLUMNS)),
        dtype=np.float32,
    )
    y = np.empty(len(validation_indices), dtype=np.int8)

    columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    row_offset = 0
    rows_loaded = 0

    print("Loading validation data in chunks...")

    for chunk in pd.read_csv(
        FEATURES_PATH,
        usecols=columns,
        chunksize=chunksize,
    ):
        chunk_end = row_offset + len(chunk)

        # Find validation indices belonging to this CSV chunk.
        left = np.searchsorted(validation_indices, row_offset)
        right = np.searchsorted(validation_indices, chunk_end)

        if left < right:
            local_positions = (
                validation_indices[left:right] - row_offset
            )
            output_positions = np.arange(left, right)

            X[output_positions] = chunk.iloc[
                local_positions
            ][FEATURE_COLUMNS].to_numpy(dtype=np.float32)

            y[output_positions] = chunk.iloc[
                local_positions
            ][TARGET_COLUMN].to_numpy(dtype=np.int8)

            rows_loaded += len(local_positions)

        row_offset = chunk_end

    if rows_loaded != len(validation_indices):
        raise ValueError(
            f"Expected {len(validation_indices)} validation rows, "
            f"but loaded {rows_loaded}."
        )

    if not np.isfinite(X).all():
        raise ValueError("Validation features contain NaN or infinity.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    print(f"Validation rows loaded: {rows_loaded:,}")
    print(f"Fraud transactions: {int(y.sum()):,}")

    return X, y


def calculate_threshold_metrics(y_true, scores, thresholds):
    """Calculate classification metrics for each threshold."""
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)

    if y_true.ndim != 1 or scores.ndim != 1:
        raise ValueError("Targets and scores must be one-dimensional.")

    if len(y_true) != len(scores) or len(y_true) == 0:
        raise ValueError("Targets and scores must have equal nonzero length.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinity.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Targets must contain only 0 and 1.")

    total_fraud = int(np.sum(y_true == 1))
    total_legitimate = int(np.sum(y_true == 0))

    if total_fraud == 0 or total_legitimate == 0:
        raise ValueError("Both fraud and legitimate rows are required.")

    results = []

    for threshold in thresholds:
        predictions = (scores >= threshold).astype(np.int8)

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

        results.append({
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "flagged_transactions": tp + fp,
        })

    return results


def select_threshold(results, minimum_recall):
    """Maximize precision, then recall, while meeting the recall target."""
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


def main():
    start_time = time.time()

    print("=" * 60)
    print("RANDOM FOREST THRESHOLD OPTIMIZATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not FEATURES_PATH.exists() or not SPLITS_PATH.exists():
        raise FileNotFoundError("Feature CSV or dataset split file not found.")

    print("\nLoading full-data Random Forest model...")
    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "classes_") or 1 not in model.classes_:
        raise ValueError("Loaded model does not contain fraud class 1.")

    fraud_class_index = int(np.where(model.classes_ == 1)[0][0])

    X_val, y_val = load_validation_data()

    print("\nGenerating fraud scores...")
    scores = np.empty(len(y_val), dtype=np.float32)

    prediction_batch_size = 100_000

    for start in range(0, len(X_val), prediction_batch_size):
        end = min(start + prediction_batch_size, len(X_val))

        probabilities = model.predict_proba(X_val[start:end])
        scores[start:end] = probabilities[:, fraud_class_index]

        print(f"Scored {end:,} / {len(X_val):,} rows")

    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)

    results = calculate_threshold_metrics(
        y_val,
        scores,
        thresholds,
    )

    average_precision = float(
        average_precision_score(y_val, scores)
    )

    for row in results:
        row["average_precision"] = average_precision

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(CSV_OUTPUT, index=False)

    best_99 = select_threshold(results, 0.99)
    best_95 = select_threshold(results, 0.95)

    summary = {
        "model": "RandomForestClassifier",
        "validation_rows": int(len(y_val)),
        "validation_fraud_rows": int(y_val.sum()),
        "average_precision": average_precision,
        "thresholds_evaluated": len(thresholds),
        "best_precision_at_recall_at_least_99_percent": best_99,
        "best_precision_at_recall_at_least_95_percent": best_95,
        "selection_note": (
            "Thresholds selected on the validation set for experimentation. "
            "A separate untouched test set is needed for final evaluation."
        ),
        "evaluation_seconds": round(time.time() - start_time, 2),
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nTHRESHOLD OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"Average precision: {average_precision:.6f}")

    for label, selected in [
        ("Recall >= 99%", best_99),
        ("Recall >= 95%", best_95),
    ]:
        print(f"\n{label}")

        if selected is None:
            print("No threshold met this recall target.")
            continue

        for key in [
            "threshold",
            "precision",
            "recall",
            "f1",
            "false_positives",
            "false_negatives",
            "flagged_transactions",
        ]:
            print(f"{key}: {selected[key]}")

    print(f"\nCSV saved: {CSV_OUTPUT}")
    print(f"Summary saved: {JSON_OUTPUT}")
    print(f"Evaluation time: {time.time() - start_time:.2f} seconds")

    del X_val, y_val, scores, model
    gc.collect()


if __name__ == "__main__":
    main()
