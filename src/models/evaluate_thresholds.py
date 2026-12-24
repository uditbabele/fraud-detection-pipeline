from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_baseline.npz"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"

RECALL_TARGETS = (0.99, 0.95)


def sigmoid(z):
    """Convert model scores into probabilities."""
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def evaluate_threshold(y_true, probabilities, threshold):
    """Calculate classification metrics for one decision threshold."""

    predictions = probabilities >= threshold

    true_positives = int(np.sum((y_true == 1) & predictions))
    false_positives = int(np.sum((y_true == 0) & predictions))
    false_negatives = int(np.sum((y_true == 1) & ~predictions))
    true_negatives = int(np.sum((y_true == 0) & ~predictions))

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

    false_positive_rate = (
        false_positives / (false_positives + true_negatives)
        if false_positives + true_negatives else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "flagged_transactions": true_positives + false_positives,
    }


def main():
    print("Loading trained model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Features not found: {FEATURES_PATH}")

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Split file not found: {SPLIT_PATH}")

    with np.load(MODEL_PATH) as model:
        weights = model["weights"]
        bias = float(model["bias"])
        feature_means = model["feature_means"]
        feature_stds = model["feature_stds"]
        feature_names = model["feature_names"].tolist()

    print("Loading validation data...")

    df = pd.read_csv(FEATURES_PATH)

    missing_columns = [
        name for name in feature_names
        if name not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing model features: {missing_columns}")

    if "isFraud" not in df.columns:
        raise ValueError("Missing target column: isFraud")

    with np.load(SPLIT_PATH) as splits:
        validation_indices = splits["validation"]

    if (
        len(validation_indices) == 0
        or np.min(validation_indices) < 0
        or np.max(validation_indices) >= len(df)
    ):
        raise ValueError("Invalid validation indices.")

    X_validation = df.iloc[validation_indices][feature_names].to_numpy(
        dtype=np.float32
    )
    y_validation = df.iloc[validation_indices]["isFraud"].to_numpy(
        dtype=np.int8
    )

    del df

    print("Applying the original training-set scaling parameters...")

    X_validation -= feature_means
    X_validation /= feature_stds

    if not np.isfinite(X_validation).all():
        raise ValueError("Validation features contain non-finite values.")

    print("Generating fraud scores...")

    probabilities = sigmoid(X_validation @ weights + bias)

    # Evaluate thresholds from 0.01 to 0.99.
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)

    results = [
        evaluate_threshold(y_validation, probabilities, threshold)
        for threshold in thresholds
    ]

    results_df = pd.DataFrame(results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "threshold_metrics.csv"
    results_df.to_csv(report_path, index=False)

    print("\nThreshold evaluation completed.")
    print(f"Validation transactions: {len(y_validation):,}")
    print(f"Actual fraud transactions: {int(y_validation.sum()):,}")

    display_columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "false_positives",
        "false_negatives",
    ]

    print("\nSelected threshold results:")
    print(
        results_df[
            results_df["threshold"].isin([0.10, 0.20, 0.30, 0.40, 0.50,
                                          0.60, 0.70, 0.80, 0.90])
        ][display_columns].to_string(index=False)
    )

    print("\nBest precision while meeting recall targets:")

    for recall_target in RECALL_TARGETS:
        eligible = results_df[
            results_df["recall"] >= recall_target
        ]

        if eligible.empty:
            print(f"No tested threshold achieved recall >= {recall_target:.0%}")
            continue

        best = eligible.sort_values(
            ["precision", "threshold"],
            ascending=[False, False]
        ).iloc[0]

        print(
            f"\nRecall target: {recall_target:.0%}"
            f"\nThreshold: {best['threshold']:.2f}"
            f"\nPrecision: {best['precision']:.4%}"
            f"\nRecall: {best['recall']:.4%}"
            f"\nFalse positives: {int(best['false_positives']):,}"
            f"\nFalse negatives: {int(best['false_negatives']):,}"
        )

    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()