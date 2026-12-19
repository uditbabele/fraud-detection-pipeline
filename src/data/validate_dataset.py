
from pathlib import Path
import json

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET = PROJECT_ROOT / "data" / "raw" / "paysim.csv"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"
INVALID_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

NUMERIC_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

ALLOWED_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
}

def validate_dataset(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    # 1. Validate the dataset structure.
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Work with a copy so the raw dataframe is not modified.
    df = df.copy()

    # 2. Check missing values.
    missing_mask = df[REQUIRED_COLUMNS].isna()

    # 3. Check numeric data types.
    numeric_data = {}

    for column in NUMERIC_COLUMNS:
        numeric_data[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    numeric_df = pd.DataFrame(numeric_data, index=df.index)

    # 4. Store validation errors for each row.
    errors = [[] for _ in range(len(df))]

    def add_error(mask, message):
        for position, is_invalid in enumerate(mask.fillna(True).tolist()):
            if is_invalid:
                errors[position].append(message)

    # Missing values.
    for column in REQUIRED_COLUMNS:
        add_error(
            missing_mask[column],
            f"{column} is missing"
        )

    # Invalid numeric values.
    for column in NUMERIC_COLUMNS:
        invalid_numeric = (
            df[column].notna()
            & numeric_df[column].isna()
        )

        add_error(
            invalid_numeric,
            f"{column} must be numeric"
        )

    # Numeric values must be finite.
    for column in NUMERIC_COLUMNS:
        values = numeric_df[column]
        non_finite = values.notna() & ~values.map(
            lambda value: abs(value) != float("inf")
        )

        # NaN values are handled by the missing-value check.
        add_error(
            non_finite,
            f"{column} must contain a finite number"
        )

    # 5. Business-rule validation.
    add_error(
        numeric_df["step"].notna()
        & (numeric_df["step"] < 0),
        "step cannot be negative"
    )

    add_error(
        numeric_df["step"].notna()
        & (numeric_df["step"] % 1 != 0),
        "step must be an integer"
    )

    add_error(
        numeric_df["amount"].notna()
        & (numeric_df["amount"] < 0),
        "amount cannot be negative"
    )

    balance_columns = [
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]

    for column in balance_columns:
        add_error(
            numeric_df[column].notna()
            & (numeric_df[column] < 0),
            f"{column} cannot be negative"
        )

    add_error(
        numeric_df["isFraud"].notna()
        & ~numeric_df["isFraud"].isin([0, 1]),
        "isFraud must be 0 or 1"
    )

    add_error(
        numeric_df["isFlaggedFraud"].notna()
        & ~numeric_df["isFlaggedFraud"].isin([0, 1]),
        "isFlaggedFraud must be 0 or 1"
    )

    # Transaction type validation.
    invalid_types = (
        df["type"].notna()
        & ~df["type"].isin(ALLOWED_TYPES)
    )

    add_error(
        invalid_types,
        "Unknown transaction type"
    )

    # 6. Detect exact duplicate rows.
    duplicate_mask = df.duplicated(keep="first")

    add_error(
        duplicate_mask,
        "Duplicate transaction row"
    )

    # 7. Build valid and invalid datasets.
    invalid_mask = pd.Series(
        [bool(row_errors) for row_errors in errors],
        index=df.index
    )

    valid_df = df.loc[~invalid_mask].copy()
    invalid_df = df.loc[invalid_mask].copy()

    invalid_df["validation_errors"] = [
        "; ".join(errors[position])
        for position in range(len(df))
        if errors[position]
    ]

    # 8. Generate validation report.
    report = {
        "dataset": file_path.name,
        "total_rows": int(len(df)),
        "valid_rows": int(len(valid_df)),
        "invalid_rows": int(len(invalid_df)),
        "duplicate_rows": int(duplicate_mask.sum()),
        "validation_passed": bool(invalid_df.empty),
        "invalid_row_reasons": {
            str(index): errors[position]
            for position, index in enumerate(df.index)
            if errors[position]
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    INVALID_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "validation_report.json"
    invalid_path = INVALID_DIR / "invalid_transactions.csv"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    invalid_df.to_csv(invalid_path, index=False)

    print("=" * 55)
    print("TRANSACTION DATA VALIDATION")
    print("=" * 55)
    print(f"Total rows:   {len(df):,}")
    print(f"Valid rows:   {len(valid_df):,}")
    print(f"Invalid rows: {len(invalid_df):,}")
    print(f"Duplicates:   {duplicate_mask.sum():,}")
    print(f"Passed:       {invalid_df.empty}")
    print(f"\nReport: {report_path}")
    print(f"Invalid records: {invalid_path}")
    print("=" * 55)

    return report, valid_df, invalid_df

if __name__ == "__main__":
    validate_dataset(DEFAULT_DATASET)