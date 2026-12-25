
import pytest

from src.models.analyze_random_forest import build_feature_importance


def test_feature_importance_is_sorted():
    result = build_feature_importance(
        [0.2, 0.7, 0.1],
        ["feature_a", "feature_b", "feature_c"],
    )

    assert result["feature"].tolist() == [
        "feature_b",
        "feature_a",
        "feature_c",
    ]


def test_feature_importance_values_are_preserved():
    result = build_feature_importance(
        [0.2, 0.7, 0.1],
        ["a", "b", "c"],
    )

    assert result.iloc[0]["importance"] == pytest.approx(0.7)


def test_mismatched_lengths_raise_error():
    with pytest.raises(ValueError):
        build_feature_importance(
            [0.2, 0.7],
            ["a", "b", "c"],
        )


def test_empty_importance_raises_error():
    with pytest.raises(ValueError):
        build_feature_importance([], [])


def test_negative_importance_raises_error():
    with pytest.raises(ValueError):
        build_feature_importance(
            [0.5, -0.1],
            ["a", "b"],
        )
