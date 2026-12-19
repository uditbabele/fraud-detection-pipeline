
import pandas as pd
import pytest

from src.data import validate_dataset as validator

def sample_transaction():
    return {
        "step": 1,
        "type": "PAYMENT",
        "amount": 500.0,
        "nameOrig": "C123",
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 500.0,
        "nameDest": "M456",
        "oldbalanceDest": 200.0,
        "newbalanceDest": 700.0,
        "isFraud": 0,
        "isFlaggedFraud": 0,
    }

def test_valid_transaction_passes(tmp_path, monkeypatch):
    row = sample_transaction()
    dataset = tmp_path / "valid.csv"

    pd.DataFrame([row]).to_csv(dataset, index=False)

    monkeypatch.setattr(validator, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(validator, "INVALID_DIR", tmp_path / "processed")

    report, valid_df, invalid_df = validator.validate_dataset(dataset)

    assert report["valid_rows"] == 1
    assert report["invalid_rows"] == 0
    assert len(valid_df) == 1
    assert len(invalid_df) == 0

def test_negative_amount_fails(tmp_path, monkeypatch):
    row = sample_transaction()
    row["amount"] = -100

    dataset = tmp_path / "invalid.csv"
    pd.DataFrame([row]).to_csv(dataset, index=False)

    monkeypatch.setattr(validator, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(validator, "INVALID_DIR", tmp_path / "processed")

    report, valid_df, invalid_df = validator.validate_dataset(dataset)

    assert report["valid_rows"] == 0
    assert report["invalid_rows"] == 1
    assert len(invalid_df) == 1
    assert "amount cannot be negative" in invalid_df.iloc[0]["validation_errors"]

def test_missing_required_column_fails(tmp_path):
    row = sample_transaction()
    del row["amount"]

    dataset = tmp_path / "missing_column.csv"
    pd.DataFrame([row]).to_csv(dataset, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        validator.validate_dataset(dataset)