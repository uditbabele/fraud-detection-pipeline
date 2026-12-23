import numpy as np

from src.models.train_baseline import (
    sigmoid,
    calculate_metrics,
    train_logistic_regression,
)


def test_sigmoid_returns_half_for_zero():
    result = sigmoid(np.array([0.0]))

    assert np.isclose(result[0], 0.5)


def test_sigmoid_outputs_are_between_zero_and_one():
    result = sigmoid(np.array([-10.0, 0.0, 10.0]))

    assert np.all(result >= 0)
    assert np.all(result <= 1)


def test_metrics_calculation():
    y_true = np.array([1, 0, 1, 0])
    probabilities = np.array([0.9, 0.8, 0.4, 0.1])

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.5
    )

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 1

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


def test_training_returns_finite_parameters():
    X = np.array([
        [-2.0, -1.0],
        [-1.0, -2.0],
        [1.0, 2.0],
        [2.0, 1.0],
    ], dtype=np.float32)

    y = np.array([0, 0, 1, 1], dtype=np.int8)

    weights, bias = train_logistic_regression(X, y)

    assert weights.shape == (2,)
    assert np.isfinite(weights).all()
    assert np.isfinite(bias)