from pathlib import Path
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "dataset_splits.npz"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "calibration"

CHUNK_SIZE = 200_000
N_BINS = 10

LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression_baseline.npz"
RF_MODEL_PATH = MODELS_DIR / "random_forest_full.joblib"
LIGHTGBM_MODEL_PATH = MODELS_DIR / "lightgbm_full.joblib"


def load_rows_by_indices(indices):
    """
    Load selected dataset rows from features.csv.

    The saved split indices refer to original CSV row positions.
    The returned DataFrame preserves the order of the requested indices.
    """
    indices = np.asarray(indices, dtype=np.int64)

    if len(indices) == 0:
        raise ValueError("No row indices were supplied.")

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate row indices found.")

    position_lookup = {
        int(row_index): position
        for position, row_index in enumerate(indices)
    }

    selected_chunks = []
    row_offset = 0

    for chunk in pd.read_csv(FEATURES_PATH, chunksize=CHUNK_SIZE):
        chunk_end = row_offset + len(chunk)

        mask = (indices >= row_offset) & (indices < chunk_end)

        if np.any(mask):
            local_indices = indices[mask] - row_offset
            selected = chunk.iloc[local_indices].copy()

            selected["__original_position"] = [
                position_lookup[int(row_index)]
                for row_index in indices[mask]
            ]

            selected_chunks.append(selected)

        row_offset = chunk_end

        if len(selected_chunks) > 0:
            selected_count = sum(len(part) for part in selected_chunks)

            if selected_count == len(indices):
                break

    if not selected_chunks:
        raise ValueError("None of the requested rows were found.")

    result = pd.concat(selected_chunks, ignore_index=True)

    if len(result) != len(indices):
        raise ValueError(
            f"Requested {len(indices)} rows but loaded {len(result)} rows."
        )

    result = result.sort_values("__original_position")
    result = result.drop(columns="__original_position")
    result = result.reset_index(drop=True)

    return result


def load_logistic_regression():
    """Load the saved NumPy Logistic Regression model."""
    saved = np.load(LOGISTIC_MODEL_PATH, allow_pickle=False)

    return {
        "weights": saved["weights"],
        "bias": float(saved["bias"]),
        "means": saved["feature_means"],
        "stds": saved["feature_stds"],
        "feature_names": saved["feature_names"].tolist(),
    }


def predict_logistic_regression(model, X):
    """Generate probabilities using the saved NumPy model."""
    X_scaled = (X - model["means"]) / model["stds"]
    X_scaled = np.clip(X_scaled, -1e6, 1e6)

    logits = X_scaled @ model["weights"] + model["bias"]
    logits = np.clip(logits, -500, 500)

    return 1.0 / (1.0 + np.exp(-logits))


def get_model_predictions(models, X):
    """Generate probability predictions from all three models."""
    predictions = {}

    predictions["logistic_regression"] = predict_logistic_regression(
        models["logistic_regression"], X
    )

    predictions["random_forest"] = models["random_forest"].predict_proba(
        X
    )[:, 1]

    predictions["lightgbm"] = models["lightgbm"].predict_proba(
        X
    )[:, 1]

    return predictions


def to_logit(probabilities):
    """
    Convert probabilities to log-odds.

    Clipping prevents log(0) and division by zero.
    """
    probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)

    return np.log(probabilities / (1 - probabilities))


def fit_platt_scaler(validation_probabilities, y_validation):
    """Fit a sigmoid calibration mapping on validation predictions."""

    probabilities = np.asarray(
        validation_probabilities,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities contain NaN or infinite values.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    calibrator = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )

    calibrator.fit(
        probabilities.reshape(-1, 1),
        y_validation,
    )

    return calibrator
    """
    Fit a sigmoid calibration mapping on validation predictions only.
    """
    validation_logits = to_logit(validation_probabilities).reshape(-1, 1)

    calibrator = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )

    calibrator.fit(validation_logits, y_validation)

    return calibrator


def apply_calibration(calibrator, probabilities):
    """Transform original probabilities into calibrated probabilities."""

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    return calibrator.predict_proba(
        probabilities.reshape(-1, 1)
    )[:, 1]
    """Transform original probabilities into calibrated probabilities."""
    logits = to_logit(probabilities).reshape(-1, 1)

    return calibrator.predict_proba(logits)[:, 1]


def expected_calibration_error(y_true, probabilities, n_bins=N_BINS):
    """
    Calculate ECE using equal-width probability bins.
    """
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probabilities, bin_edges[1:-1])

    ece = 0.0

    for bin_id in range(n_bins):
        mask = bin_ids == bin_id

        if not np.any(mask):
            continue

        average_confidence = probabilities[mask].mean()
        actual_frequency = y_true[mask].mean()
        bin_fraction = mask.mean()

        ece += bin_fraction * abs(
            average_confidence - actual_frequency
        )

    return float(ece)


def evaluate_probabilities(y_true, probabilities):
    """Calculate probability quality and ranking metrics."""

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    if len(y_true) != len(probabilities):
        raise ValueError("Labels and probabilities must have equal length.")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty inputs.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities contain NaN or infinite values.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    if len(np.unique(y_true)) < 2:
        raise ValueError("Both classes must be present for evaluation.")

    # Use original probabilities for ranking and calibration metrics.
    raw_probabilities = probabilities

    # Clip only for numerically stable log loss.
    safe_probabilities = np.clip(
        raw_probabilities,
        1e-7,
        1 - 1e-7,
    )

    return {
        "brier_score": float(
            brier_score_loss(y_true, raw_probabilities)
        ),
        "log_loss": float(
            log_loss(y_true, safe_probabilities, labels=[0, 1])
        ),
        "ece": expected_calibration_error(
            y_true,
            raw_probabilities,
        ),
        "average_precision": float(
            average_precision_score(y_true, raw_probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, raw_probabilities)
        ),
    }
    """Calculate probability quality and ranking metrics."""
    probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)

    return {
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "log_loss": float(
            log_loss(y_true, probabilities, labels=[0, 1])
        ),
        "ece": expected_calibration_error(y_true, probabilities),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
    }


def save_reliability_diagram(y_true, predictions, output_path):
    """Save reliability diagrams for all three models."""
    plt.figure(figsize=(9, 7))

    for model_name, probabilities in predictions.items():
        observed_frequency, mean_predicted_probability = calibration_curve(
            y_true,
            probabilities,
            n_bins=N_BINS,
            strategy="uniform",
        )

        plt.plot(
            mean_predicted_probability,
            observed_frequency,
            marker="o",
            label=model_name.replace("_", " ").title(),
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraud frequency")
    plt.title("Model Reliability Diagram — Test Data")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset split indices...")

    split_data = np.load(SPLITS_PATH)

    validation_indices = split_data["validation"]
    test_indices = split_data["test"]

    print("Validation rows:", len(validation_indices))
    print("Test rows:", len(test_indices))

    print("\nLoading models...")

    models = {
        "logistic_regression": load_logistic_regression(),
        "random_forest": joblib.load(RF_MODEL_PATH),
        "lightgbm": joblib.load(LIGHTGBM_MODEL_PATH),
    }

    feature_names = models["logistic_regression"]["feature_names"]

    print("\nLoading validation dataset...")

    validation_df = load_rows_by_indices(validation_indices)

    X_validation = validation_df[feature_names].to_numpy(
        dtype=np.float64
    )
    y_validation = validation_df["isFraud"].to_numpy(dtype=np.int8)

    print("Generating validation predictions...")

    validation_predictions = get_model_predictions(
        models,
        X_validation,
    )

    print("\nFitting Platt scaling models...")

    calibrators = {}

    for model_name, probabilities in validation_predictions.items():
        calibrators[model_name] = fit_platt_scaler(
            probabilities,
            y_validation,
        )

        joblib.dump(
            calibrators[model_name],
            REPORT_DIR / f"{model_name}_platt_scaler.joblib",
        )

        print(f"Calibrator fitted: {model_name}")

    del validation_df, X_validation, y_validation
    del validation_predictions

    print("\nLoading untouched test dataset...")

    test_df = load_rows_by_indices(test_indices)

    X_test = test_df[feature_names].to_numpy(dtype=np.float64)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int8)

    print("Generating test predictions...")

    original_predictions = get_model_predictions(models, X_test)

    calibrated_predictions = {
        model_name: apply_calibration(
            calibrators[model_name],
            probabilities,
        )
        for model_name, probabilities in original_predictions.items()
    }

    print("\nEvaluating original and calibrated probabilities...")

    results = []

    for model_name in original_predictions:
        original_metrics = evaluate_probabilities(
            y_test,
            original_predictions[model_name],
        )

        calibrated_metrics = evaluate_probabilities(
            y_test,
            calibrated_predictions[model_name],
        )

        results.append({
            "model": model_name,
            "version": "original",
            **original_metrics,
        })

        results.append({
            "model": model_name,
            "version": "platt_calibrated",
            **calibrated_metrics,
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "calibration_metrics.csv",
        index=False,
    )

    with open(
        REPORT_DIR / "calibration_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    save_reliability_diagram(
        y_test,
        calibrated_predictions,
        REPORT_DIR / "calibrated_reliability_diagram.png",
    )

    save_reliability_diagram(
        y_test,
        original_predictions,
        REPORT_DIR / "original_reliability_diagram.png",
    )

    print("\nCalibration results:")
    print(results_df.to_string(index=False))

    print("\nSaved reports to:", REPORT_DIR)


if __name__ == "__main__":
    main()