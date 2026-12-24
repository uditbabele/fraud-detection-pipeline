import numpy as np

from src.models.evaluate_thresholds import evaluate_threshold


def test_threshold_metrics():
    y_true = np.array([1, 0, 1, 0])
    probabilities = np.array([0.9, 0.8, 0.4, 0.1])

    result = evaluate_threshold(
        y_true,
        probabilities,
        threshold=0.5
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5


def test_higher_threshold_does_not_increase_false_positives():
    y_true = np.array([1, 0, 1, 0, 0])
    probabilities = np.array([0.9, 0.8, 0.7, 0.4, 0.2])

    low = evaluate_threshold(y_true, probabilities, 0.5)
    high = evaluate_threshold(y_true, probabilities, 0.8)

    assert high["false_positives"] <= low["false_positives"]


def test_higher_threshold_does_not_increase_recall():
    y_true = np.array([1, 0, 1, 0, 0])
    probabilities = np.array([0.9, 0.8, 0.7, 0.4, 0.2])

    low = evaluate_threshold(y_true, probabilities, 0.5)
    high = evaluate_threshold(y_true, probabilities, 0.8)

    assert high["recall"] <= low["recall"]


def test_all_legitimate_predictions():
    y_true = np.array([1, 0, 1, 0])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])

    result = evaluate_threshold(
        y_true,
        probabilities,
        threshold=0.5
    )

    assert result["true_positives"] == 0
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 2
    assert result["true_negatives"] == 2
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0