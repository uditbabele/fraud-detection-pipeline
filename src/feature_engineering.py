import pandas as pd


def create_features(df):

    # transaction amount log transform
    df["log_amount"] = df["Amount"].apply(lambda x: x + 1).apply(lambda x: x)

    # transaction per hour
    df["hour"] = df["Time"] // 3600

    # transaction per user window simulation
    df["amount_squared"] = df["Amount"] ** 2

    return df