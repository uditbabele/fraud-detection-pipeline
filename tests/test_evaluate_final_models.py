
import numpy as np
import pytest

from src.models.evaluate_final_models import (
    calculate_metrics,
    sigmoid,
)


def test_sigmoid_returns_values_between_zero_and_one():
    values = np.array([-10.0, 0.0, 10.0])

    result = sigmoid(values)

    assert np.all(result >= 0)
    assert np.all(result <= 1)
    assert result[1] == pytest.approx(0.5)


def test_sigmoid_handles_extreme_values():
    values = np.array([-1000.0, 1000.0])

    result = sigmoid(values)

    assert np.isfinite(result).all()
    assert result[0] < 0.01
    assert result[1] > 0.99


def test_calculate_metrics_confusion_counts():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    probabilities = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])

    result = calculate_metrics(
        "Test Model",
        y_true,
        probabilities,
        0.5,
    )

    assert result["true_positives"] == 2
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 2


def test_calculate_metrics_precision_recall():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.9, 0.2])

    result = calculate_metrics(
        "Test Model",
        y_true,
        probabilities,
        0.25,
    )

    # The evaluator currently uses a fixed threshold of 0.5.
    assert result["threshold"] == 0.5
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)


def test_calculate_metrics_rates_and_throughput():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.9, 0.2])

    result = calculate_metrics(
        "Test Model",
        y_true,
        probabilities,
        2.0,
    )

    assert result["false_positive_rate"] == pytest.approx(0.5)
    assert result["false_negative_rate"] == pytest.approx(0.5)
    assert result["inference_seconds"] == 2.0
    assert result["inference_rows_per_second"] == pytest.approx(2.0)
