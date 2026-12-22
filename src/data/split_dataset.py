

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
SPLIT_PATH = SPLIT_DIR / "dataset_splits.npz"

TARGET_COLUMN = "isFraud"
RANDOM_STATE = 42


def allocate_class_counts(y, target_size):
    """
    Allocate an exact number of rows across classes
    while keeping class proportions as close as possible.
    """

    classes, counts = np.unique(y, return_counts=True)

    if target_size < 0 or target_size > len(y):
        raise ValueError("Invalid target split size.")

    if target_size == 0:
        return {label: 0 for label in classes}

    ideal_counts = counts * (target_size / len(y))
    allocated = np.floor(ideal_counts).astype(int)

    remaining = target_size - allocated.sum()

    # Give remaining rows to classes with the largest fractional remainder.
    fractional_parts = ideal_counts - allocated
    order = np.argsort(-fractional_parts, kind="stable")

    for index in order[:remaining]:
        allocated[index] += 1

    return {
        label: int(count)
        for label, count in zip(classes, allocated)
    }


def split_dataset(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """
    Create reproducible stratified train, validation and test indices.

    Target proportions: 70%, 15%, 15%.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise")

    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    if not y.isin([0, 1]).all():
        raise ValueError("Target column must contain only 0 and 1.")

    classes, class_counts = np.unique(y.to_numpy(), return_counts=True)

    if len(classes) != 2:
        raise ValueError("Both classes must be present for stratified splitting.")

    if class_counts.min() < 3:
        raise ValueError("Each class must have at least 3 records.")

    total_rows = len(df)

    train_size = int(total_rows * 0.70)
    validation_size = int(total_rows * 0.15)
    test_size = total_rows - train_size - validation_size

    rng = np.random.default_rng(random_state)

    # Allocate the exact training size proportionally across classes.
    train_counts = allocate_class_counts(y.to_numpy(), train_size)

    train_indices = []
    remaining_indices = []

    # Shuffle each class independently and take its training allocation.
    for label in classes:
        class_indices = np.flatnonzero(y.to_numpy() == label)
        class_indices = rng.permutation(class_indices)

        count = train_counts[label]

        train_indices.extend(class_indices[:count])
        remaining_indices.extend(class_indices[count:])

    train_indices = rng.permutation(np.asarray(train_indices, dtype=int))
    remaining_indices = np.asarray(remaining_indices, dtype=int)

    # Allocate validation rows proportionally from remaining data.
    remaining_y = y.iloc[remaining_indices].to_numpy()
    validation_counts = allocate_class_counts(
        remaining_y,
        validation_size
    )

    validation_indices = []
    test_indices = []

    for label in classes:
        class_indices = remaining_indices[remaining_y == label]
        class_indices = rng.permutation(class_indices)

        count = validation_counts[label]

        validation_indices.extend(class_indices[:count])
        test_indices.extend(class_indices[count:])

    validation_indices = rng.permutation(
        np.asarray(validation_indices, dtype=int)
    )

    test_indices = rng.permutation(
        np.asarray(test_indices, dtype=int)
    )

    splits = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }

    if len(test_indices) != test_size:
        raise ValueError("Unexpected test split size.")

    return splits


def validate_splits(splits, total_rows):

    required = {"train", "validation", "test"}

    if set(splits) != required:
        raise ValueError("Splits must contain train, validation and test.")

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    for name, indices in splits.items():
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate indices in {name} split.")

        if np.any(indices < 0) or np.any(indices >= total_rows):
            raise ValueError(f"Out-of-range indices in {name} split.")

    if np.intersect1d(train, validation).size:
        raise ValueError("Training and validation splits overlap.")

    if np.intersect1d(train, test).size:
        raise ValueError("Training and test splits overlap.")

    if np.intersect1d(validation, test).size:
        raise ValueError("Validation and test splits overlap.")

    all_indices = np.concatenate([train, validation, test])

    if len(all_indices) != total_rows:
        raise ValueError("Some dataset rows are missing.")

    if not np.array_equal(np.sort(all_indices), np.arange(total_rows)):
        raise ValueError("Splits do not cover every row exactly once.")


def main():

    print("Loading engineered features...")

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURES_PATH}\n"
            "Run src/features/build_features.py first."
        )

    df = pd.read_csv(FEATURES_PATH)

    print(f"Total records: {len(df):,}")
    print(f"Fraud records: {(df[TARGET_COLUMN] == 1).sum():,}")
    print(f"Legitimate records: {(df[TARGET_COLUMN] == 0).sum():,}")

    print("\nCreating stratified splits...")

    splits = split_dataset(df)
    validate_splits(splits, len(df))

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        SPLIT_PATH,
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
    )

    print("\nSplit summary:")

    for name, indices in splits.items():
        fraud_count = int(df.iloc[indices][TARGET_COLUMN].sum())
        fraud_percentage = fraud_count / len(indices) * 100

        print(
            f"{name.capitalize():12} "
            f"Rows: {len(indices):,} | "
            f"Fraud: {fraud_count:,} | "
            f"Fraud rate: {fraud_percentage:.6f}%"
        )

    print(f"\nSaved split indices to: {SPLIT_PATH}")
    print("Dataset splitting completed successfully.")


if __name__ == "__main__":
    main()
