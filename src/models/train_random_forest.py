
from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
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

MODEL_PATH = MODEL_DIR / "random_forest_sample.joblib"
REPORT_PATH = REPORT_DIR / "random_forest_validation.json"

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

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42
CHUNK_SIZE = 100_000


def load_sampled_training_data():
    """Load a reproducible random sample from the training split."""

    splits = np.load(SPLIT_PATH)

    train_indices = splits["train"]

    if len(train_indices) < SAMPLE_SIZE:
        raise ValueError("Training split is smaller than the requested sample.")

    rng = np.random.default_rng(RANDOM_STATE)

    selected_indices = np.sort(
        rng.choice(train_indices, size=SAMPLE_SIZE, replace=False)
    )

    X_parts = []
    y_parts = []

    selected_position = 0
    row_offset = 0

    for chunk in pd.read_csv(DATASET_PATH, chunksize=CHUNK_SIZE):
        chunk_end = row_offset + len(chunk)

        start = np.searchsorted(selected_indices, row_offset, side="left")
        end = np.searchsorted(selected_indices, chunk_end, side="left")

        if start < end:
            local_indices = selected_indices[start:end] - row_offset

            selected_rows = chunk.iloc[local_indices]

            X_parts.append(
                selected_rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            )

            y_parts.append(
                selected_rows[TARGET_COLUMN].to_numpy(dtype=np.int8)
            )

            selected_position += len(selected_rows)

        row_offset = chunk_end

        del chunk

    if selected_position != SAMPLE_SIZE:
        raise ValueError(
            f"Expected {SAMPLE_SIZE} rows, found {selected_position}."
        )

    X_train = np.concatenate(X_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)

    del X_parts, y_parts
    gc.collect()

    return X_train, y_train


def load_validation_data():
    """Load only validation rows, using chunked CSV reading."""

    splits = np.load(SPLIT_PATH)
    validation_indices = np.sort(splits["validation"])

    X_parts = []
    y_parts = []

    row_offset = 0
    selected_count = 0

    for chunk in pd.read_csv(DATASET_PATH, chunksize=CHUNK_SIZE):
        chunk_end = row_offset + len(chunk)

        start = np.searchsorted(
            validation_indices, row_offset, side="left"
        )
        end = np.searchsorted(
            validation_indices, chunk_end, side="left"
        )

        if start < end:
            local_indices = validation_indices[start:end] - row_offset
            selected_rows = chunk.iloc[local_indices]

            X_parts.append(
                selected_rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            )

            y_parts.append(
                selected_rows[TARGET_COLUMN].to_numpy(dtype=np.int8)
            )

            selected_count += len(selected_rows)

        row_offset = chunk_end

        del chunk

    if selected_count != len(validation_indices):
        raise ValueError("Validation row count does not match saved split.")

    X_validation = np.concatenate(X_parts, axis=0)
    y_validation = np.concatenate(y_parts, axis=0)

    del X_parts, y_parts
    gc.collect()

    return X_validation, y_validation


def evaluate_model(model, X_validation, y_validation):
    """Calculate validation metrics at the default 0.5 threshold."""

    probabilities = model.predict_proba(X_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_validation, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_validation, predictions)),
        "precision": float(precision_score(
            y_validation, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_validation, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            y_validation, predictions, zero_division=0
        )),
        "average_precision": float(
            average_precision_score(y_validation, probabilities)
        ),
        "threshold": 0.5,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "validation_rows": int(len(y_validation)),
        "validation_fraud_rows": int(y_validation.sum()),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DAY 8 - RANDOM FOREST TRAINING")
    print("=" * 60)

    print("\nLoading sampled training data...")
    X_train, y_train = load_sampled_training_data()

    print("Training rows:", len(y_train))
    print("Training fraud:", int(y_train.sum()))
    print("Training legitimate:", int((y_train == 0).sum()))
    print("Training features:", X_train.shape[1])

    print("\nLoading validation data...")
    X_validation, y_validation = load_validation_data()

    print("Validation rows:", len(y_validation))
    print("Validation fraud:", int(y_validation.sum()))

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=12,
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
    )

    print("\nStarting Random Forest training...")
    start_time = time.time()

    model.fit(X_train, y_train)

    training_seconds = time.time() - start_time

    print(f"Training completed in {training_seconds:.2f} seconds.")

    del X_train, y_train
    gc.collect()

    print("\nEvaluating validation data...")
    metrics = evaluate_model(model, X_validation, y_validation)

    metrics["training_rows"] = SAMPLE_SIZE
    metrics["training_seconds"] = round(training_seconds, 2)
    metrics["model"] = "RandomForestClassifier"

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nVALIDATION RESULTS")
    print("=" * 60)

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nModel saved:", MODEL_PATH)
    print("Report saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
