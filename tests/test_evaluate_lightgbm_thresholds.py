
import numpy as np
import pytest

from src.models.evaluate_lightgbm_thresholds import (
    calculate_metrics,
    evaluate_thresholds,
    select_threshold,
)


def test_calculate_metrics():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    probabilities = np.array([0.9, 0.8, 0.7, 0.2, 0.3, 0.1])

    result = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.5,
    )

    assert result["true_positives"] == 2
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 2
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)


def test_calculate_metrics_no_positive_predictions():
    y_true = np.array([1, 0, 1, 0])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])

    result = calculate_metrics(y_true, probabilities, 0.5)

    assert result["true_positives"] == 0
    assert result["false_positives"] == 0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_evaluate_thresholds_returns_99_results():
    y_true = np.array([1, 0, 1, 0])
    probabilities = np.array([0.9, 0.8, 0.7, 0.1])

    results = evaluate_thresholds(y_true, probabilities)

    assert len(results) == 99
    assert results[0]["threshold"] == 0.01
    assert results[-1]["threshold"] == 0.99


def test_select_threshold_respects_minimum_recall():
    results = [
        {"threshold": 0.80, "precision": 0.90, "recall": 0.98},
        {"threshold": 0.90, "precision": 0.85, "recall": 0.995},
        {"threshold": 0.95, "precision": 0.92, "recall": 0.99},
    ]

    selected = select_threshold(results, 0.99)

    assert selected["threshold"] == 0.95
    assert selected["recall"] == 0.99


def test_select_threshold_prefers_higher_recall_when_precision_ties():
    results = [
        {"threshold": 0.90, "precision": 0.95, "recall": 0.991},
        {"threshold": 0.85, "precision": 0.95, "recall": 0.995},
        {"threshold": 0.80, "precision": 0.94, "recall": 0.998},
    ]

    selected = select_threshold(results, 0.99)

    assert selected["threshold"] == 0.85
    assert selected["recall"] == 0.995


def test_select_threshold_returns_none_when_no_candidate_qualifies():
    results = [
        {"threshold": 0.80, "precision": 0.90, "recall": 0.90},
        {"threshold": 0.90, "precision": 0.95, "recall": 0.94},
    ]

    selected = select_threshold(results, 0.99)

    assert selected is None
