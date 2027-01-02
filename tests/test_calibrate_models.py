import numpy as np
import pytest

from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration.calibrate_models import (
    to_logit,
    fit_platt_scaler,
    apply_calibration,
    expected_calibration_error,
    evaluate_probabilities,
)


def test_to_logit_returns_finite_values():
    probabilities = np.array([0.0, 0.5, 1.0])

    result = to_logit(probabilities)

    assert np.all(np.isfinite(result))
    assert result[1] == pytest.approx(0.0)


def test_platt_scaler_fits():
    probabilities = np.array([
        0.01, 0.02, 0.05, 0.1, 0.2,
        0.7, 0.8, 0.9, 0.95, 0.99,
    ])

    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    calibrator = fit_platt_scaler(probabilities, labels)

    assert calibrator.coef_[0][0] > 0


def test_calibrated_probabilities_are_valid():
    probabilities = np.array([
        0.01, 0.02, 0.05, 0.1, 0.2,
        0.7, 0.8, 0.9, 0.95, 0.99,
    ])

    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    calibrator = fit_platt_scaler(probabilities, labels)

    calibrated = apply_calibration(calibrator, probabilities)

    assert np.all(calibrated >= 0)
    assert np.all(calibrated <= 1)


def test_positive_platt_coefficient_preserves_ranking():
    probabilities = np.array([
        0.01, 0.02, 0.05, 0.1, 0.2,
        0.7, 0.8, 0.9, 0.95, 0.99,
    ])

    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    calibrator = fit_platt_scaler(probabilities, labels)
    calibrated = apply_calibration(calibrator, probabilities)

    assert calibrator.coef_[0][0] > 0

    assert average_precision_score(
        labels, probabilities
    ) == pytest.approx(
        average_precision_score(labels, calibrated)
    )

    assert roc_auc_score(
        labels, probabilities
    ) == pytest.approx(
        roc_auc_score(labels, calibrated)
    )


def test_ece_is_zero_for_perfect_predictions():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])

    assert expected_calibration_error(
        labels, probabilities
    ) == pytest.approx(0.0)


def test_evaluate_probabilities_returns_expected_metrics():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    result = evaluate_probabilities(labels, probabilities)

    assert result["brier_score"] >= 0
    assert result["log_loss"] >= 0
    assert result["ece"] >= 0
    assert result["average_precision"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)


def test_evaluate_probabilities_rejects_invalid_input():
    labels = np.array([0, 1])
    probabilities = np.array([0.2, 1.2])

    with pytest.raises(ValueError):
        evaluate_probabilities(labels, probabilities)


def test_evaluate_probabilities_rejects_nan():
    labels = np.array([0, 1])
    probabilities = np.array([0.2, np.nan])

    with pytest.raises(ValueError):
        evaluate_probabilities(labels, probabilities)