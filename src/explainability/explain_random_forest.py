
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_full.joblib"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLITS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "explainability"
    / "random_forest"
)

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

RANDOM_STATE = 42
SAMPLE_SIZE = 1000
CHUNK_SIZE = 250_000


def load_test_sample():
    """
    Load a reproducible sample from the untouched test split.

    The saved split file contains original row positions.
    We use those positions to select test rows from the CSV.
    """
    with np.load(SPLITS_PATH) as split_data:
        test_indices = np.sort(split_data["test"])

    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(SAMPLE_SIZE, len(test_indices))
    selected_indices = np.sort(
        rng.choice(test_indices, size=sample_size, replace=False)
    )

    selected_frames = []
    row_offset = 0

    for chunk in pd.read_csv(FEATURES_PATH, chunksize=CHUNK_SIZE):
        chunk_end = row_offset + len(chunk)

        left = np.searchsorted(
            selected_indices, row_offset, side="left"
        )
        right = np.searchsorted(
            selected_indices, chunk_end, side="left"
        )

        local_indices = selected_indices[left:right] - row_offset

        if len(local_indices):
            selected_frames.append(chunk.iloc[local_indices])

        row_offset = chunk_end

        if right == len(selected_indices):
            break

    if not selected_frames:
        raise ValueError("No test sample was loaded.")

    sample_df = pd.concat(selected_frames, ignore_index=True)

    if len(sample_df) != sample_size:
        raise ValueError(
            f"Expected {sample_size} rows, loaded {len(sample_df)}."
        )

    X_sample = sample_df[FEATURE_COLUMNS].astype(np.float64)
    y_sample = sample_df[TARGET_COLUMN].astype(np.int32)

    if not np.isfinite(X_sample.to_numpy()).all():
        raise ValueError("Sample contains NaN or infinite feature values.")

    return X_sample, y_sample


def extract_fraud_class_shap_values(shap_values):
    """
    Extract SHAP values for class 1 (fraud).

    SHAP versions may return either:
    - a list with one array per class, or
    - a three-dimensional array with classes on the last axis.
    """
    if isinstance(shap_values, list):
        if len(shap_values) < 2:
            raise ValueError("Expected SHAP values for two classes.")
        return np.asarray(shap_values[1])

    values = np.asarray(shap_values)

    if values.ndim == 3:
        if values.shape[-1] < 2:
            raise ValueError("Expected two class outputs.")
        return values[:, :, 1]

    if values.ndim == 2:
        # Some SHAP versions return only the positive-class values.
        return values

    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DAY 13 - RANDOM FOREST SHAP EXPLAINABILITY")
    print("=" * 65)

    print("\nLoading test sample...")
    X_sample, y_sample = load_test_sample()

    print(f"Sample transactions: {len(X_sample):,}")
    print(f"Actual fraud cases:  {int(y_sample.sum()):,}")

    print("\nLoading Random Forest model...")
    model = joblib.load(MODEL_PATH)

    print("\nCreating SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    print("Calculating SHAP values...")
    raw_shap_values = explainer.shap_values(
        X_sample,
        check_additivity=False,
    )

    fraud_shap_values = extract_fraud_class_shap_values(
        raw_shap_values
    )

    if fraud_shap_values.shape != (
        len(X_sample),
        len(FEATURE_COLUMNS),
    ):
        raise ValueError(
            "Unexpected fraud SHAP matrix shape: "
            f"{fraud_shap_values.shape}"
        )

    expected_values = np.asarray(explainer.expected_value).reshape(-1)

    if len(expected_values) < 2:
        raise ValueError(
            f"Unexpected expected_value: {explainer.expected_value}"
        )

    fraud_base_value = float(expected_values[1])

    explanation = shap.Explanation(
        values=fraud_shap_values,
        base_values=np.full(len(X_sample), fraud_base_value),
        data=X_sample.to_numpy(),
        feature_names=FEATURE_COLUMNS,
    )

    # 1. Global feature importance
    print("\nGenerating global feature importance...")

    mean_absolute_shap = np.mean(
        np.abs(fraud_shap_values),
        axis=0,
    )

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_absolute_shap": mean_absolute_shap,
    }).sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    importance_path = OUTPUT_DIR / "shap_feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    # 2. SHAP bar plot
    plt.figure()
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_global_bar.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # 3. SHAP beeswarm plot
    plt.figure()
    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # 4. Explain the highest-scoring transaction in the sample.
    print("\nGenerating individual transaction explanation...")

    probabilities = model.predict_proba(X_sample)[:, 1]
    selected_position = int(np.argmax(probabilities))

    individual_explanation = explanation[selected_position]

    plt.figure()
    shap.plots.waterfall(
        individual_explanation,
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_individual_waterfall.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # Save the transaction details and model prediction.
    transaction_record = X_sample.iloc[selected_position].to_dict()
    transaction_record["actual_is_fraud"] = int(
        y_sample.iloc[selected_position]
    )
    transaction_record["predicted_fraud_probability"] = float(
        probabilities[selected_position]
    )
    transaction_record["predicted_is_fraud"] = int(
        probabilities[selected_position] >= 0.5
    )

    with open(
        OUTPUT_DIR / "explained_transaction.json",
        "w",
        encoding="utf-8",
    ) as file:
        import json
        json.dump(transaction_record, file, indent=4)

    # Save raw SHAP values for further analysis.
    np.savez_compressed(
        OUTPUT_DIR / "shap_values.npz",
        shap_values=fraud_shap_values,
        base_value=fraud_base_value,
        feature_names=np.array(FEATURE_COLUMNS),
    )

    print("\nTop 10 features by mean absolute SHAP value:")
    print(importance_df.head(10).to_string(index=False))

    print("\nGenerated reports:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {path.name}")

    print("\nRandom Forest SHAP analysis completed.")


if __name__ == "__main__":
    main()
