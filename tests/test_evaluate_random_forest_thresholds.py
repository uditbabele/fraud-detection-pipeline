
import pytest

from src.models.evaluate_random_forest_thresholds import (
    calculate_threshold_metrics,
    select_threshold,
)


def test_threshold_metrics_at_point_five():
    y_true = [1, 1, 0, 0]
    scores = [0.9, 0.4, 0.8, 0.1]

    results = calculate_threshold_metrics(
        y_true, scores, [0.5]
    )

    result = results[0]

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_higher_threshold_reduces_or_preserves_false_positives():
    y_true = [1, 1, 0, 0]
    scores = [0.9, 0.6, 0.7, 0.2]

    results = calculate_threshold_metrics(
        y_true, scores, [0.5, 0.8]
    )

    assert (
        results[1]["false_positives"]
        <= results[0]["false_positives"]
    )


def test_threshold_one_does_not_flag_scores_below_one():
    y_true = [1, 0]
    scores = [0.99, 0.98]

    results = calculate_threshold_metrics(
        y_true, scores, [1.0]
    )

    assert results[0]["true_positives"] == 0
    assert results[0]["false_positives"] == 0


def test_select_threshold_meeting_recall_target():
    results = [
        {"threshold": 0.5, "precision": 0.8, "recall": 0.99},
        {"threshold": 0.7, "precision": 0.9, "recall": 0.95},
        {"threshold": 0.8, "precision": 0.95, "recall": 0.90},
    ]

    selected = select_threshold(results, 0.95)

    assert selected["threshold"] == 0.7
    assert selected["precision"] == 0.9


def test_select_threshold_returns_none_when_target_unreachable():
    results = [
        {"threshold": 0.7, "precision": 0.9, "recall": 0.90},
    ]

    assert select_threshold(results, 0.99) is None


def test_invalid_target_values_raise_error():
    with pytest.raises(ValueError):
        calculate_threshold_metrics(
            [1, 2], [0.8, 0.2], [0.5]
        )


def test_mismatched_lengths_raise_error():
    with pytest.raises(ValueError):
        calculate_threshold_metrics(
            [1, 0], [0.8], [0.5]
        )
