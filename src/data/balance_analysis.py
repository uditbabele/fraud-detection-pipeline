
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "paysim.csv"

df = pd.read_csv(DATASET)

df["sender_balance_change"] = (
    df["oldbalanceOrg"] - df["newbalanceOrig"]
)

df["receiver_balance_change"] = (
    df["newbalanceDest"] - df["oldbalanceDest"]
)

columns = [
    "amount",
    "sender_balance_change",
    "receiver_balance_change",
]

for column in columns:
    print(f"\n{'=' * 60}")
    print(f"{column.upper()} — DISTRIBUTION")
    print("=" * 60)

    print(
        df.groupby("isFraud")[column]
        .quantile([0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1])
        .unstack()
        .to_string()
    )
