
from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_full.joblib"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLITS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "explainability"
    / "lightgbm"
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
EXPLANATION_SAMPLE_SIZE = 1000
BACKGROUND_SAMPLE_SIZE = 100
CHUNK_SIZE = 250_000


def load_sample_from_indices(indices, sample_size):
    """Load a reproducible sample from specified original CSV row indices."""
    indices = np.sort(np.asarray(indices, dtype=np.int64))

    rng = np.random.default_rng(RANDOM_STATE)
    actual_size = min(sample_size, len(indices))

    selected_indices = np.sort(
        rng.choice(indices, size=actual_size, replace=False)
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
        raise ValueError("No rows were loaded for the requested sample.")

    sample_df = pd.concat(selected_frames, ignore_index=True)

    if len(sample_df) != actual_size:
        raise ValueError(
            f"Expected {actual_size} rows, loaded {len(sample_df)}."
        )

    X = sample_df[FEATURE_COLUMNS].astype(np.float64)
    y = sample_df[TARGET_COLUMN].astype(np.int32)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Sample contains NaN or infinite values.")

    return X, y


def load_explanation_and_background_samples():
    """Use test rows for explanations and training rows as SHAP background."""
    with np.load(SPLITS_PATH) as split_data:
        train_indices = split_data["train"]
        test_indices = split_data["test"]

    X_background, _ = load_sample_from_indices(
        train_indices,
        BACKGROUND_SAMPLE_SIZE,
    )

    X_explain, y_explain = load_sample_from_indices(
        test_indices,
        EXPLANATION_SAMPLE_SIZE,
    )

    return X_background, X_explain, y_explain


def extract_fraud_class_shap_values(shap_values):
    """Extract the fraud-class values from supported SHAP output shapes."""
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
        return values

    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DAY 13 - LIGHTGBM SHAP EXPLAINABILITY")
    print("=" * 65)

    print("\nLoading training background and test explanation samples...")
    X_background, X_sample, y_sample = (
        load_explanation_and_background_samples()
    )

    print(f"Background rows: {len(X_background):,}")
    print(f"Explanation rows: {len(X_sample):,}")
    print(f"Actual fraud cases in explanation sample: {int(y_sample.sum()):,}")

    print("\nLoading LightGBM model...")
    model = joblib.load(MODEL_PATH)

    print("\nCreating probability-based SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(
        model,
        data=X_background,
        feature_perturbation="interventional",
        model_output="probability",
    )

    print("Calculating SHAP values...")
    raw_shap_values = explainer.shap_values(
        X_sample,
        check_additivity=False,
    )

    fraud_shap_values = extract_fraud_class_shap_values(
        raw_shap_values
    )

    expected_shape = (len(X_sample), len(FEATURE_COLUMNS))

    if fraud_shap_values.shape != expected_shape:
        raise ValueError(
            f"Expected SHAP shape {expected_shape}, "
            f"got {fraud_shap_values.shape}."
        )

    expected_values = np.asarray(explainer.expected_value).reshape(-1)

    if len(expected_values) != 1:
        raise ValueError(
            "Expected a single probability output for binary "
            f"classification, got {explainer.expected_value}."
        )

    fraud_base_value = float(expected_values[0])

    explanation = shap.Explanation(
        values=fraud_shap_values,
        base_values=np.full(len(X_sample), fraud_base_value),
        data=X_sample.to_numpy(),
        feature_names=FEATURE_COLUMNS,
    )

    # Global feature importance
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

    importance_df.to_csv(
        OUTPUT_DIR / "shap_feature_importance.csv",
        index=False,
    )

    # Global bar plot
    plt.figure()
    shap.plots.bar(
        explanation,
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_global_bar.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # Beeswarm plot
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

    # Explain highest-scoring transaction in the sample
    probabilities = model.predict_proba(X_sample)[:, 1]
    selected_position = int(np.argmax(probabilities))

    plt.figure()
    shap.plots.waterfall(
        explanation[selected_position],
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
        json.dump(transaction_record, file, indent=4)

    np.savez_compressed(
        OUTPUT_DIR / "shap_values.npz",
        shap_values=fraud_shap_values,
        base_value=fraud_base_value,
        feature_names=np.array(FEATURE_COLUMNS),
    )

    print("\nTop 10 LightGBM features by mean absolute SHAP:")
    print(importance_df.head(10).to_string(index=False))

    print("\nGenerated reports:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {path.name}")

    print("\nLightGBM SHAP analysis completed.")


if __name__ == "__main__":
    main()
