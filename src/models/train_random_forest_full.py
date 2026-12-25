
from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"

MODEL_PATH = MODEL_DIR / "random_forest_full.joblib"
REPORT_PATH = REPORT_DIR / "random_forest_full_validation.json"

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
CHUNK_SIZE = 100_000


def load_split_data(split_name):
    """Load only rows belonging to a particular saved split."""

    with np.load(SPLIT_PATH) as splits:
        selected_indices = np.sort(splits[split_name])

    X_parts = []
    y_parts = []
    row_offset = 0
    selected_count = 0

    for chunk in pd.read_csv(DATASET_PATH, chunksize=CHUNK_SIZE):
        chunk_end = row_offset + len(chunk)

        start = np.searchsorted(
            selected_indices, row_offset, side="left"
        )
        end = np.searchsorted(
            selected_indices, chunk_end, side="left"
        )

        if start < end:
            local_indices = selected_indices[start:end] - row_offset
            selected_rows = chunk.iloc[local_indices]

            X_parts.append(
                selected_rows[FEATURE_COLUMNS].to_numpy(
                    dtype=np.float32
                )
            )
            y_parts.append(
                selected_rows[TARGET_COLUMN].to_numpy(
                    dtype=np.int8
                )
            )

            selected_count += len(selected_rows)

        row_offset = chunk_end
        del chunk

    if selected_count != len(selected_indices):
        raise ValueError(
            f"{split_name}: expected {len(selected_indices)} rows, "
            f"loaded {selected_count}"
        )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    del X_parts, y_parts
    gc.collect()

    return X, y


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FULL TRAINING DATA - RANDOM FOREST")
    print("=" * 60)

    print("\nLoading complete training split...")
    X_train, y_train = load_split_data("train")

    print("Training shape:", X_train.shape)
    print("Fraud transactions:", int(y_train.sum()))
    print("Legitimate transactions:", int((y_train == 0).sum()))

    print("\nLoading validation split...")
    X_validation, y_validation = load_split_data("validation")

    print("Validation shape:", X_validation.shape)
    print("Validation fraud:", int(y_validation.sum()))

    model = RandomForestClassifier(
        n_estimators=30,
        max_depth=12,
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )

    print("\nStarting full-data Random Forest training...")
    start_time = time.time()

    model.fit(X_train, y_train)

    training_seconds = time.time() - start_time

    print(f"Training time: {training_seconds:.2f} seconds")

    del X_train, y_train
    gc.collect()

    print("\nEvaluating validation data...")
    probabilities = model.predict_proba(X_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "model": "RandomForestClassifier",
        "training_rows": 4453834,
        "trees": 30,
        "max_depth": 12,
        "threshold": 0.5,
        "precision": float(
            precision_score(y_validation, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_validation, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_validation, predictions, zero_division=0)
        ),
        "average_precision": float(
            average_precision_score(y_validation, probabilities)
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "training_seconds": round(training_seconds, 2),
        "validation_rows": int(len(y_validation)),
    }

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nFULL-DATA VALIDATION RESULTS")
    print("=" * 60)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nModel saved:", MODEL_PATH)
    print("Report saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
