
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_sample.joblib"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "random_forest_feature_importance.csv"

FEATURE_COLUMNS = [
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
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


def build_feature_importance(importances, feature_names):
    """Create a sorted feature-importance DataFrame."""

    if len(importances) != len(feature_names):
        raise ValueError("Feature names and importance values must match.")

    if len(importances) == 0:
        raise ValueError("Feature importance cannot be empty.")

    if not all(pd.notna(value) for value in importances):
        raise ValueError("Importance values must be finite.")

    if any(value < 0 for value in importances):
        raise ValueError("Importance values cannot be negative.")

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    })

    return importance.sort_values(
        by="importance",
        ascending=False,
    ).reset_index(drop=True)


def main():
    model = joblib.load(MODEL_PATH)

    importance = build_feature_importance(
        model.feature_importances_,
        FEATURE_COLUMNS,
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(REPORT_PATH, index=False)

    print("\nRANDOM FOREST FEATURE IMPORTANCE")
    print("=" * 55)
    print(importance.to_string(index=False))

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
