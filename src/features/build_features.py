
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "paysim.csv"

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "features.csv"
)

TARGET_COLUMN = "isFraud"

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]


# ============================================================
# REQUIRED INPUT COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud",
]


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def build_features(df: pd.DataFrame):
    """
    Transform raw PaySim transactions into model-ready features.

    Only pre-transaction information is used.

    Returns:
        X: Model input features.
        y: Fraud target labels.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input dataset is empty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = df[REQUIRED_COLUMNS].copy()

    # --------------------------------------------------------
    # 1. VALIDATE INPUT
    # --------------------------------------------------------

    if data.isnull().any().any():
        raise ValueError(
            "Input contains missing values."
        )

    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "isFraud",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    if not np.isfinite(
        data[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Input contains non-finite numeric values."
        )

    if (data[["amount", "oldbalanceOrg", "oldbalanceDest"]] < 0).any().any():
        raise ValueError(
            "Amounts and balances cannot be negative."
        )

    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "isFraud must contain only 0 and 1."
        )

    if not data["type"].isin(TRANSACTION_TYPES).all():
        raise ValueError(
            "Input contains unsupported transaction types."
        )

    # --------------------------------------------------------
    # 2. SEPARATE TARGET
    # --------------------------------------------------------

    y = data[TARGET_COLUMN].astype("int8").copy()

    # Never include the target in model input.
    X = data[
        [
            "step",
            "type",
            "amount",
            "oldbalanceOrg",
            "oldbalanceDest",
        ]
    ].copy()

    # --------------------------------------------------------
    # 3. AMOUNT FEATURES
    # --------------------------------------------------------

    # Log transformation reduces the effect of extreme values.
    X["log_amount"] = np.log1p(X["amount"])

    # --------------------------------------------------------
    # 4. BALANCE RATIO FEATURES
    # --------------------------------------------------------

    # How large is the transaction compared with sender balance?
    X["sender_balance_ratio"] = (
        X["amount"] / (X["oldbalanceOrg"] + 1.0)
    )

    # How large is the transaction compared with receiver balance?
    X["receiver_balance_ratio"] = (
        X["amount"] / (X["oldbalanceDest"] + 1.0)
    )

    # --------------------------------------------------------
    # 5. BALANCE INDICATOR FEATURES
    # --------------------------------------------------------

    X["amount_exceeds_sender_balance"] = (
        X["amount"] > X["oldbalanceOrg"]
    ).astype("int8")

    X["sender_balance_is_zero"] = (
        X["oldbalanceOrg"] == 0
    ).astype("int8")

    X["receiver_balance_is_zero"] = (
        X["oldbalanceDest"] == 0
    ).astype("int8")

    # --------------------------------------------------------
    # 6. TRANSACTION TYPE ENCODING
    # --------------------------------------------------------

    X = pd.get_dummies(
        X,
        columns=["type"],
        prefix="type",
        dtype="int8"
    )

    # Ensure all expected transaction type columns exist.
    for transaction_type in TRANSACTION_TYPES:
        column = f"type_{transaction_type}"

        if column not in X.columns:
            X[column] = 0

    # Consistent column order.
    feature_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "log_amount",
        "sender_balance_ratio",
        "receiver_balance_ratio",
        "amount_exceeds_sender_balance",
        "sender_balance_is_zero",
        "receiver_balance_is_zero",
    ] + [
        f"type_{transaction_type}"
        for transaction_type in TRANSACTION_TYPES
    ]

    X = X[feature_columns]

    # --------------------------------------------------------
    # 7. FINAL VALIDATION
    # --------------------------------------------------------

    if X.isnull().any().any():
        raise ValueError(
            "Generated features contain missing values."
        )

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Generated features contain non-finite values."
        )

    if TARGET_COLUMN in X.columns:
        raise AssertionError(
            "Target leakage: isFraud found in feature columns."
        )

    return X, y


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("DAY 4 - FRAUD DETECTION FEATURE ENGINEERING")
    print("=" * 60)

    print("\nLoading PaySim dataset...")

    df = pd.read_csv(
        DATASET_PATH,
        usecols=REQUIRED_COLUMNS
    )

    print(f"Input records: {len(df):,}")

    print("\nBuilding features...")

    X, y = build_features(df)

    print("\nFeature engineering completed.")

    print(f"Number of transactions: {len(X):,}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Fraud records: {int(y.sum()):,}")

    print("\nFeature columns:")
    for column in X.columns:
        print(f"- {column}")

    print("\nSaving processed features...")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output = X.copy()
    output[TARGET_COLUMN] = y

    output.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(f"\nSaved to: {OUTPUT_PATH}")

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
