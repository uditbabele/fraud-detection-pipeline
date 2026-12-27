
from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"

MODEL_PATH = MODEL_DIR / "lightgbm_full.joblib"
REPORT_PATH = REPORT_DIR / "lightgbm_full_validation.json"
IMPORTANCE_PATH = REPORT_DIR / "lightgbm_feature_importance.csv"


# ============================================================
# CONFIGURATION
# ============================================================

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
RANDOM_STATE = 42
THRESHOLD = 0.5


# ============================================================
# DATA LOADING
# ============================================================

def load_split_data(split_name):
    """Load only rows belonging to a saved dataset split."""

    if split_name not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported split: {split_name}")

    selected_indices = None

    with np.load(SPLIT_PATH) as splits:
        selected_indices = np.sort(splits[split_name])

    if len(selected_indices) == 0:
        raise ValueError(f"{split_name} split is empty.")

    X_parts = []
    y_parts = []

    row_offset = 0
    selected_count = 0

    for chunk in pd.read_csv(
        DATASET_PATH,
        chunksize=CHUNK_SIZE
    ):
        chunk_end = row_offset + len(chunk)

        start = np.searchsorted(
            selected_indices,
            row_offset,
            side="left"
        )

        end = np.searchsorted(
            selected_indices,
            chunk_end,
            side="left"
        )

        if start < end:

            local_indices = (
                selected_indices[start:end] - row_offset
            )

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
            f"loaded {selected_count}."
        )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    del X_parts, y_parts
    gc.collect()

    return X, y


# ============================================================
# MODEL TRAINING
# ============================================================

def train_lightgbm(X_train, y_train):
    """Train a class-weighted LightGBM classifier."""

    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training data must contain both classes."
        )

    scale_pos_weight = negative_count / positive_count

    print(f"Fraud records: {positive_count:,}")
    print(f"Legitimate records: {negative_count:,}")
    print(f"Positive class weight: {scale_pos_weight:.4f}")

    model = LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )

    print("\nStarting LightGBM training...")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_seconds = time.time() - start_time

    print(
        f"\nTraining completed in "
        f"{training_seconds:.2f} seconds."
    )

    return model, scale_pos_weight, training_seconds


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, X_validation, y_validation):
    """Evaluate LightGBM at a fixed threshold of 0.5."""

    probabilities = model.predict_proba(X_validation)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "precision": float(
            precision_score(
                y_validation,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_validation,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_validation,
                predictions,
                zero_division=0
            )
        ),
        "average_precision": float(
            average_precision_score(
                y_validation,
                probabilities
            )
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "flagged_transactions": int(predictions.sum()),
    }

    return metrics, probabilities


# ============================================================
# MAIN
# ============================================================

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DAY 10 - LIGHTGBM FRAUD DETECTION")
    print("=" * 65)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATASET_PATH}"
        )

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset split file not found: {SPLIT_PATH}"
        )

    print("\nLoading training split...")

    X_train, y_train = load_split_data("train")

    print("Training shape:", X_train.shape)
    print("Training fraud:", int(y_train.sum()))

    print("\nLoading validation split...")

    X_validation, y_validation = load_split_data("validation")

    print("Validation shape:", X_validation.shape)
    print("Validation fraud:", int(y_validation.sum()))

    print("\nTraining LightGBM...")

    model, scale_pos_weight, training_seconds = train_lightgbm(
        X_train,
        y_train
    )

    del X_train, y_train
    gc.collect()

    print("\nEvaluating validation data...")

    metrics, probabilities = evaluate_model(
        model,
        X_validation,
        y_validation
    )

    report = {
        "model": "LightGBM",
        "training_rows": 4453834,
        "validation_rows": int(len(y_validation)),
        "features": FEATURE_COLUMNS,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "scale_pos_weight": float(scale_pos_weight),
        "threshold": THRESHOLD,
        "training_seconds": round(training_seconds, 2),
        **metrics,
    }

    # Save trained model.
    joblib.dump(model, MODEL_PATH)

    # Save evaluation report.
    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    # Save feature importance.
    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(
        IMPORTANCE_PATH,
        index=False
    )

    print("\n" + "=" * 65)
    print("LIGHTGBM VALIDATION RESULTS")
    print("=" * 65)

    for name, value in report.items():
        print(f"{name}: {value}")

    print("\nFeature importance:")
    print(importance_df.to_string(index=False))

    print("\nSaved artifacts:")
    print("Model:", MODEL_PATH)
    print("Report:", REPORT_PATH)
    print("Feature importance:", IMPORTANCE_PATH)

    print("\nDAY 10 LIGHTGBM TRAINING COMPLETED")


if __name__ == "__main__":
    main()
