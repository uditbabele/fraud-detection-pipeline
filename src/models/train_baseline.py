
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "logistic_regression_baseline.npz"

TARGET_COLUMN = "isFraud"
RANDOM_STATE = 42
EPOCHS = 5
BATCH_SIZE = 8192
LEARNING_RATE = 0.03


def sigmoid(z):
    """Convert model scores into probabilities between 0 and 1."""
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def calculate_metrics(y_true, probabilities, threshold=0.5):
    """Calculate classification metrics without scikit-learn."""

    predictions = (probabilities >= threshold).astype(np.int8)

    true_positives = int(np.sum((y_true == 1) & (predictions == 1)))
    false_positives = int(np.sum((y_true == 0) & (predictions == 1)))
    false_negatives = int(np.sum((y_true == 1) & (predictions == 0)))
    true_negatives = int(np.sum((y_true == 0) & (predictions == 0)))

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (
        true_positives + true_negatives
    ) / len(y_true)

    # Average Precision: area-style summary of the precision-recall curve.
    order = np.argsort(-probabilities)
    sorted_labels = y_true[order]

    cumulative_true_positives = np.cumsum(sorted_labels)
    ranks = np.arange(1, len(sorted_labels) + 1)

    precision_at_rank = cumulative_true_positives / ranks
    positive_count = int(np.sum(y_true))

    average_precision = (
        np.sum(precision_at_rank * sorted_labels) / positive_count
        if positive_count else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(average_precision),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
    }


def train_logistic_regression(X, y):
    """Train class-weighted Logistic Regression using mini-batches."""

    rng = np.random.default_rng(RANDOM_STATE)

    positive_count = int(np.sum(y == 1))
    negative_count = int(np.sum(y == 0))

    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training data must contain both classes.")

    # Balanced class weights: give rare fraud examples more influence.
    positive_weight = len(y) / (2.0 * positive_count)
    negative_weight = len(y) / (2.0 * negative_count)

    sample_weights = np.where(
        y == 1,
        positive_weight,
        negative_weight
    ).astype(np.float32)

    weights = np.zeros(X.shape[1], dtype=np.float32)
    bias = 0.0

    for epoch in range(EPOCHS):

        shuffled_indices = rng.permutation(len(y))

        total_loss = 0.0
        batch_count = 0

        for start in range(0, len(y), BATCH_SIZE):

            batch_indices = shuffled_indices[start:start + BATCH_SIZE]

            X_batch = X[batch_indices]
            y_batch = y[batch_indices]
            weight_batch = sample_weights[batch_indices]

            scores = X_batch @ weights + bias
            probabilities = sigmoid(scores)

            epsilon = 1e-7

            loss = -np.sum(
                weight_batch * (
                    y_batch * np.log(probabilities + epsilon)
                    + (1 - y_batch) * np.log(1 - probabilities + epsilon)
                )
            ) / np.sum(weight_batch)

            error = (probabilities - y_batch) * weight_batch
            error /= np.sum(weight_batch)

            gradient_weights = X_batch.T @ error
            gradient_bias = np.sum(error)

            weights -= LEARNING_RATE * gradient_weights
            bias -= LEARNING_RATE * gradient_bias

            total_loss += float(loss)
            batch_count += 1

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Weighted loss: {total_loss / batch_count:.6f}"
        )

    return weights, float(bias)


def main():

    print("Loading feature dataset...")

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Features not found: {FEATURES_PATH}")

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Split file not found: {SPLIT_PATH}")

    df = pd.read_csv(FEATURES_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    feature_columns = [
        column for column in df.columns
        if column != TARGET_COLUMN
    ]

    y_all = df[TARGET_COLUMN].to_numpy(dtype=np.int8)

    print("Loading saved split indices...")

    with np.load(SPLIT_PATH) as saved_splits:
        train_indices = saved_splits["train"]
        validation_indices = saved_splits["validation"]

    if (
        len(train_indices) == 0
        or len(validation_indices) == 0
        or np.max(train_indices) >= len(df)
        or np.max(validation_indices) >= len(df)
    ):
        raise ValueError("Invalid saved split indices.")

    print("Preparing training and validation data...")

    X_all = df[feature_columns].to_numpy(dtype=np.float32)
    del df

    X_train = X_all[train_indices]
    X_validation = X_all[validation_indices]

    y_train = y_all[train_indices]
    y_validation = y_all[validation_indices]

    del X_all, y_all

    # Fit scaling parameters on training data only.
    feature_means = X_train.mean(axis=0)
    feature_stds = X_train.std(axis=0)

    feature_stds[feature_stds < 1e-8] = 1.0

    X_train -= feature_means
    X_train /= feature_stds

    X_validation -= feature_means
    X_validation /= feature_stds

    if not np.isfinite(X_train).all():
        raise ValueError("Training features contain non-finite values.")

    if not np.isfinite(X_validation).all():
        raise ValueError("Validation features contain non-finite values.")

    print(f"Training records: {len(y_train):,}")
    print(f"Validation records: {len(y_validation):,}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Fraud training records: {int(y_train.sum()):,}")

    print("\nTraining Logistic Regression...")

    weights, bias = train_logistic_regression(X_train, y_train)

    print("\nEvaluating on validation data...")

    validation_probabilities = sigmoid(
        X_validation @ weights + bias
    )

    metrics = calculate_metrics(
        y_validation,
        validation_probabilities,
        threshold=0.5
    )

    print("\nValidation metrics at threshold 0.5:")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        MODEL_PATH,
        weights=weights,
        bias=np.array(bias),
        feature_means=feature_means,
        feature_stds=feature_stds,
        feature_names=np.array(feature_columns),
        threshold=np.array(0.5),
    )

    print(f"\nModel saved to: {MODEL_PATH}")
    print("Baseline model training completed successfully.")


if __name__ == "__main__":
    main()
