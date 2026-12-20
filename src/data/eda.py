
from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = PROJECT_ROOT / "data" / "raw" / "paysim.csv"

REPORT_DIR = PROJECT_ROOT / "data" / "reports"

CHART_DIR = REPORT_DIR / "charts"

REPORT_PATH = REPORT_DIR / "eda_report.json"


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_dataset():
    """Load and verify the complete PaySim dataset."""

    print("Loading PaySim dataset...")

    if not DATASET.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET}"
        )

    df = pd.read_csv(DATASET)

    required_columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["isFraud"].isna().any():
        raise ValueError("Target column contains missing values.")

    if not df["isFraud"].isin([0, 1]).all():
        raise ValueError("isFraud must contain only 0 and 1.")

    print("\nDataset loaded successfully.")
    print(f"Total transactions: {len(df):,}")
    print(f"Fraud transactions: {int(df['isFraud'].sum()):,}")
    print(
        "Legitimate transactions:",
        int((df["isFraud"] == 0).sum())
    )

    return df


# ============================================================
# 3. FRAUD DISTRIBUTION ANALYSIS
# ============================================================

def analyze_fraud_distribution(df):
    """Analyze legitimate and fraudulent transaction counts."""

    print("Analyzing fraud distribution...")

    total = len(df)

    fraud_count = int(df["isFraud"].sum())

    legitimate_count = int(
        (df["isFraud"] == 0).sum()
    )

    fraud_percentage = (fraud_count / total) * 100

    legitimate_percentage = (
        legitimate_count / total
    ) * 100

    ratio = (
        legitimate_count / fraud_count
        if fraud_count > 0 else None
    )

    return {
        "total_transactions": total,
        "fraud_transactions": fraud_count,
        "legitimate_transactions": legitimate_count,
        "fraud_percentage": fraud_percentage,
        "legitimate_percentage": legitimate_percentage,
        "fraud_to_legitimate_ratio": ratio,
    }


# ============================================================
# 4. TRANSACTION TYPE ANALYSIS
# ============================================================

def analyze_transaction_types(df):
    """Calculate transaction counts and fraud rates by type."""

    print("Analyzing transaction types...")

    result = (
        df.groupby("type")
        .agg(
            transaction_count=("isFraud", "count"),
            fraud_count=("isFraud", "sum")
        )
        .reset_index()
    )

    result["fraud_rate"] = (
        result["fraud_count"]
        / result["transaction_count"]
    )

    result["fraud_rate_percentage"] = (
        result["fraud_rate"] * 100
    )

    result = result.sort_values(
        "fraud_rate",
        ascending=False
    )

    return result


# ============================================================
# 5. TRANSACTION AMOUNT ANALYSIS
# ============================================================

def analyze_amounts(df):
    """Analyze transaction amounts by fraud class."""

    print("Analyzing transaction amounts...")

    result = (
        df.groupby("isFraud")["amount"]
        .agg(
            [
                "count",
                "mean",
                "median",
                "min",
                "max"
            ]
        )
        .reset_index()
    )

    return result


# ============================================================
# 6. BALANCE CHANGE ANALYSIS
# ============================================================

def analyze_balance_changes(df):
    """Analyze sender and receiver balance changes."""

    print("Analyzing balance changes...")

    data = df.copy()

    # Sender balance change
    data["sender_balance_change"] = (
        data["oldbalanceOrg"]
        - data["newbalanceOrig"]
    )

    # Receiver balance change
    data["receiver_balance_change"] = (
        data["newbalanceDest"]
        - data["oldbalanceDest"]
    )

    result = (
        data.groupby("isFraud")
        .agg(
            sender_mean=("sender_balance_change", "mean"),
            sender_median=("sender_balance_change", "median"),
            receiver_mean=("receiver_balance_change", "mean"),
            receiver_median=("receiver_balance_change", "median"),
        )
    )

    return result


# ============================================================
# 7. FRAUD RATE OVER TIME ANALYSIS
# ============================================================

def analyze_fraud_over_time(df):
    """Calculate fraud counts and rates for every PaySim step."""

    print("Analyzing fraud over time...")

    result = (
        df.groupby("step")
        .agg(
            total_transactions=("isFraud", "count"),
            fraud_transactions=("isFraud", "sum")
        )
        .reset_index()
        .sort_values("step")
    )

    result["fraud_rate"] = (
        result["fraud_transactions"]
        / result["total_transactions"]
    ) * 100

    # Weighted rolling fraud rate.
    window = 24

    rolling_fraud = (
        result["fraud_transactions"]
        .rolling(window=window, min_periods=1)
        .sum()
    )

    rolling_total = (
        result["total_transactions"]
        .rolling(window=window, min_periods=1)
        .sum()
    )

    result["rolling_fraud_rate"] = (
        rolling_fraud / rolling_total
    ) * 100

    return result


# ============================================================
# 8. CHART GENERATION
# ============================================================

def generate_charts(df, type_stats, time_stats):
    """Generate all EDA visualizations."""

    print("\nGenerating charts...")

    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # CHART 1: FRAUD DISTRIBUTION
    # --------------------------------------------------------

    counts = (
        df["isFraud"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    labels = ["Legitimate", "Fraud"]

    values = [
        int(counts.loc[0]),
        int(counts.loc[1])
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(labels, values)

    # Log scale makes both classes visible.
    ax.set_yscale("log")

    ax.set_title("Fraud vs Legitimate Transactions")
    ax.set_xlabel("Transaction Class")
    ax.set_ylabel("Number of Transactions (log scale)")

    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:,}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center"
        )

    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "fraud_distribution.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------------------------
    # CHART 2: FRAUD RATE BY TRANSACTION TYPE
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        type_stats["type"],
        type_stats["fraud_rate_percentage"]
    )

    ax.set_title("Fraud Rate by Transaction Type")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Fraud Rate (%)")

    for bar, rate in zip(
        bars,
        type_stats["fraud_rate_percentage"]
    ):
        ax.annotate(
            f"{rate:.3f}%",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "fraud_by_type.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------------------------
    # CHART 3: AMOUNT DISTRIBUTION
    # --------------------------------------------------------

    legitimate = df.loc[
        df["isFraud"] == 0, "amount"
    ]

    fraud = df.loc[
        df["isFraud"] == 1, "amount"
    ]

    # Sample legitimate transactions to reduce memory usage.
    legitimate_sample = legitimate.sample(
        n=min(200_000, len(legitimate)),
        random_state=42
    )

    # Use every fraud transaction.
    legitimate_log = np.log1p(legitimate_sample)
    fraud_log = np.log1p(fraud)

    combined = pd.concat(
        [legitimate_log, fraud_log],
        ignore_index=True
    )

    # Use common histogram bins.
    bins = np.histogram_bin_edges(
        combined,
        bins=50
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    axes[0].hist(
        legitimate_log,
        bins=bins,
        density=True,
        alpha=0.75
    )

    axes[0].set_title("Legitimate Transaction Amounts")
    axes[0].set_xlabel("log(1 + transaction amount)")
    axes[0].set_ylabel("Density")
    axes[0].grid(alpha=0.2)

    axes[1].hist(
        fraud_log,
        bins=bins,
        density=True,
        alpha=0.75
    )

    axes[1].set_title("Fraudulent Transaction Amounts")
    axes[1].set_xlabel("log(1 + transaction amount)")
    axes[1].set_ylabel("Density")
    axes[1].grid(alpha=0.2)

    fig.suptitle(
        "Transaction Amount Distribution by Class"
    )

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "amount_distribution_comparison.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------------------------
    # CHART 4: FRAUD RATE OVER TIME
    # --------------------------------------------------------

    print("Generating fraud rate over time chart...")

    # Verify that this is the complete dataset.
    print("\nTime analysis dataset verification:")
    print(f"Total records: {len(df):,}")
    print(f"Fraud records: {int(df['isFraud'].sum()):,}")
    print(
        "Legitimate records:",
        int((df["isFraud"] == 0).sum())
    )

    print(
        "Minimum transactions per step:",
        int(time_stats["total_transactions"].min())
    )

    print(
        "Maximum transactions per step:",
        int(time_stats["total_transactions"].max())
    )

    print(
        "Maximum fraud rate:",
        round(time_stats["fraud_rate"].max(), 6),
        "%"
    )

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        time_stats["step"],
        time_stats["fraud_rate"],
        alpha=0.3,
        linewidth=1,
        label="Fraud rate per step"
    )

    ax.plot(
        time_stats["step"],
        time_stats["rolling_fraud_rate"],
        linewidth=2,
        label="24-step weighted rolling average"
    )

    ax.set_title("Fraud Rate Over Time")
    ax.set_xlabel("PaySim Step")
    ax.set_ylabel("Fraud Rate (%)")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "fraud_rate_over_time.png",
        dpi=150
    )

    plt.close()

    print(f"\nCharts saved in: {CHART_DIR}")


# ============================================================
# 9. JSON REPORT GENERATION
# ============================================================

def save_report(
    fraud_distribution,
    transaction_types,
    amount_statistics,
    balance_statistics
):
    """Save EDA results as a JSON report."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": DATASET.name,

        "fraud_distribution": fraud_distribution,

        "transaction_types": (
            transaction_types.to_dict(orient="records")
        ),

        "amount_statistics": (
            amount_statistics.to_dict(orient="records")
        ),

        "balance_statistics": (
            balance_statistics.to_dict(orient="index")
        ),
    }

    # Convert NumPy types into JSON-compatible Python types.
    def convert_value(value):
        if isinstance(value, (np.integer,)):
            return int(value)

        if isinstance(value, (np.floating,)):
            return float(value)

        if isinstance(value, np.bool_):
            return bool(value)

        if pd.isna(value):
            return None

        raise TypeError(
            f"Object of type {type(value).__name__} "
            "is not JSON serializable"
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=convert_value,
            allow_nan=False
        )

    print(f"\nEDA report saved to: {REPORT_PATH}")


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():

    print("\n" + "=" * 55)
    print("PAYSIM EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    # Load complete dataset.
    df = load_dataset()

    # Run analyses.
    fraud_distribution = analyze_fraud_distribution(df)

    transaction_types = analyze_transaction_types(df)

    amount_statistics = analyze_amounts(df)

    balance_statistics = analyze_balance_changes(df)

    time_statistics = analyze_fraud_over_time(df)

    # Generate charts.
    generate_charts(
        df,
        transaction_types,
        time_statistics
    )

    # Save JSON report.
    save_report(
        fraud_distribution,
        transaction_types,
        amount_statistics,
        balance_statistics
    )

    # Print results.
    print("\n" + "=" * 55)
    print("EXPLORATORY DATA ANALYSIS RESULTS")
    print("=" * 55)

    for key, value in fraud_distribution.items():
        print(f"{key}: {value}")

    print("\n--- FRAUD RATE BY TRANSACTION TYPE ---")

    print(
        transaction_types.to_string(index=False)
    )

    print("\n--- AMOUNT STATISTICS ---")

    print(
        amount_statistics.to_string(index=False)
    )

    print("\n--- BALANCE STATISTICS ---")

    print(
        balance_statistics.to_string()
    )

    print("\n" + "=" * 55)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
