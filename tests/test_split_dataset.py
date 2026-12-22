
import numpy as np
import pandas as pd
import pytest

from src.data.split_dataset import split_dataset, validate_splits

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "amount": range(100),
        "isFraud": [0] * 90 + [1] * 10,
    })

def test_split_sizes(sample_data):
    splits = split_dataset(sample_data)

    assert len(splits["train"]) == 70
    assert len(splits["validation"]) == 15
    assert len(splits["test"]) == 15

def test_no_overlap_between_splits(sample_data):
    splits = split_dataset(sample_data)

    assert len(np.intersect1d(
        splits["train"], splits["validation"]
    )) == 0

    assert len(np.intersect1d(
        splits["train"], splits["test"]
    )) == 0

    assert len(np.intersect1d(
        splits["validation"], splits["test"]
    )) == 0

def test_all_rows_are_used(sample_data):
    splits = split_dataset(sample_data)

    all_indices = np.concatenate(list(splits.values()))

    assert len(all_indices) == len(sample_data)
    assert len(np.unique(all_indices)) == len(sample_data)

def test_stratification_preserves_fraud_classes(sample_data):
    splits = split_dataset(sample_data)

    for indices in splits.values():
        fraud_count = sample_data.iloc[indices]["isFraud"].sum()

        assert fraud_count > 0
        assert fraud_count < len(indices)

def test_split_is_reproducible(sample_data):
    first = split_dataset(sample_data, random_state=42)
    second = split_dataset(sample_data, random_state=42)

    for name in first:
        np.testing.assert_array_equal(first[name], second[name])

def test_missing_target_is_rejected():
    df = pd.DataFrame({"amount": [100, 200]})

    with pytest.raises(ValueError, match="Missing target column"):
        split_dataset(df)

def test_invalid_target_is_rejected():
    df = pd.DataFrame({
        "amount": [100, 200, 300],
        "isFraud": [0, 1, 2],
    })

    with pytest.raises(ValueError, match="only 0 and 1"):
        split_dataset(df)

def test_empty_dataset_is_rejected():
    df = pd.DataFrame({
        "amount": [],
        "isFraud": [],
    })

    with pytest.raises(ValueError, match="cannot be empty"):
        split_dataset(df)

def test_validate_splits_rejects_overlap():
    splits = {
        "train": np.array([0, 1, 2]),
        "validation": np.array([2, 3]),
        "test": np.array([4, 5]),
    }

    with pytest.raises(ValueError, match="overlap"):
        validate_splits(splits, 6)