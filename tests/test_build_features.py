
import pandas as pd
import pytest

from src.features.build_features import build_features


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "step": [1, 2, 3],
        "type": ["TRANSFER", "CASH_OUT", "PAYMENT"],
        "amount": [50000.0, 2000.0, 500.0],
        "oldbalanceOrg": [60000.0, 10000.0, 5000.0],
        "oldbalanceDest": [10000.0, 20000.0, 1000.0],
        "isFraud": [1, 0, 0],

        # These columns must not become model features.
        "newbalanceOrig": [10000.0, 8000.0, 4500.0],
        "newbalanceDest": [60000.0, 22000.0, 1500.0],
        "isFlaggedFraud": [0, 0, 0],
    })


def test_feature_generation_returns_features_and_target(sample_data):
    X, y = build_features(sample_data)

    assert len(X) == 3
    assert len(y) == 3
    assert X.shape[1] == 15


def test_target_is_not_in_features(sample_data):
    X, y = build_features(sample_data)

    assert "isFraud" not in X.columns
    assert "newbalanceOrig" not in X.columns
    assert "newbalanceDest" not in X.columns
    assert "isFlaggedFraud" not in X.columns


def test_amount_features_are_correct(sample_data):
    X, y = build_features(sample_data)

    assert X.iloc[0]["amount"] == 50000.0

    assert X.iloc[0]["sender_balance_ratio"] == pytest.approx(
        50000 / 60001
    )

    assert X.iloc[0]["amount_exceeds_sender_balance"] == 0


def test_transaction_type_encoding(sample_data):
    X, y = build_features(sample_data)

    assert X.iloc[0]["type_TRANSFER"] == 1
    assert X.iloc[1]["type_CASH_OUT"] == 1
    assert X.iloc[2]["type_PAYMENT"] == 1


def test_missing_columns_are_rejected(sample_data):
    sample_data = sample_data.drop(columns=["amount"])

    with pytest.raises(ValueError, match="Missing required columns"):
        build_features(sample_data)


def test_negative_amount_is_rejected(sample_data):
    sample_data.loc[0, "amount"] = -100

    with pytest.raises(ValueError, match="cannot be negative"):
        build_features(sample_data)


def test_missing_values_are_rejected(sample_data):
    sample_data.loc[0, "amount"] = float("nan")

    with pytest.raises(ValueError, match="missing values"):
        build_features(sample_data)
