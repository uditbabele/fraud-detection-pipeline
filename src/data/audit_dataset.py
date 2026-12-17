
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "raw" / "paysim.csv"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"

def detect_label_column(df):
    """Find the fraud label column in supported datasets."""
    candidates = ["isFraud", "Class", "is_fraud"]

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Fraud label not found. Expected one of: "
        + ", ".join(candidates)
    )

def detect_time_column(df):
    """Find a candidate event-time column."""
    candidates = ["step", "Time", "timestamp", "transaction_time"]

    for column in candidates:
        if column in df.columns:
            return column

    return None

def audit_dataset(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Place the CSV inside data/raw/."
        )

    print("=" * 60)
    print("REAL-TIME FRAUD DETECTION - DATASET AUDIT")
    print("=" * 60)

    df = pd.read_csv(file_path)

    label_column = detect_label_column(df)
    time_column = detect_time_column(df)

    # Basic dataset information
    rows, columns = df.shape

    print(f"\nDataset: {file_path.name}")
    print(f"Rows: {rows:,}")
    print(f"Columns: {columns}")
    print(f"Fraud label: {label_column}")
    print(f"Time column: {time_column}")

    # Missing values
    missing = df.isnull().sum()
    missing_columns = missing[missing > 0]

    # Duplicate rows
    duplicate_rows = int(df.duplicated().sum())

    # Label distribution
    label_counts = df[label_column].value_counts(dropna=False)
    fraud_count = int((df[label_column] == 1).sum())
    legitimate_count = int((df[label_column] == 0).sum())

    fraud_percentage = (
        fraud_count / rows * 100 if rows else 0
    )

    # Numeric columns
    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    # Time range and ordering
    time_summary = None

    if time_column:
        time_values = df[time_column].dropna()

        if not time_values.empty:
            time_summary = {
                "minimum": str(time_values.min()),
                "maximum": str(time_values.max()),
                "monotonic_increasing": bool(
                    time_values.is_monotonic_increasing
                ),
            }

    # Print results
    print("\n--- FRAUD DISTRIBUTION ---")
    print(label_counts.to_string())
    print(f"\nFraud transactions: {fraud_count:,}")
    print(f"Legitimate transactions: {legitimate_count:,}")
    print(f"Fraud percentage: {fraud_percentage:.4f}%")

    print("\n--- DATA QUALITY ---")
    print(f"Duplicate rows: {duplicate_rows:,}")
    print(f"Columns with missing values: {len(missing_columns)}")

    if len(missing_columns):
        print(missing_columns.to_string())
    else:
        print("No missing values detected.")

    print("\n--- NUMERIC SUMMARY ---")
    print(df[numeric_columns].describe().to_string())

    if time_summary:
        print("\n--- TIME SUMMARY ---")
        print(time_summary)

    # Build a machine-readable report
    report = {
        "dataset": file_path.name,
        "rows": int(rows),
        "columns": int(columns),
        "label_column": label_column,
        "time_column": time_column,
        "fraud_count": fraud_count,
        "legitimate_count": legitimate_count,
        "fraud_percentage": round(fraud_percentage, 6),
        "duplicate_rows": duplicate_rows,
        "missing_values": {
            str(key): int(value)
            for key, value in missing_columns.items()
        },
        "label_distribution": {
            str(key): int(value)
            for key, value in label_counts.items()
        },
        "time_summary": time_summary,
        "numeric_columns": numeric_columns,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "dataset_audit.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print(f"Audit report saved to: {report_path}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audit a fraud detection CSV dataset."
    )

    parser.add_argument(
        "--file",
        default=str(DEFAULT_DATASET),
        help="Path to the dataset CSV file",
    )

    args = parser.parse_args()
    audit_dataset(args.file)