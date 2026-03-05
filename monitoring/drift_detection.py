import pandas as pd


def check_drift(old_data, new_data):

    old_mean = old_data["Amount"].mean()
    new_mean = new_data["Amount"].mean()

    if abs(old_mean - new_mean) > 100:

        print("Data drift detected")

    else:

        print("No drift")


old = pd.read_csv("data/creditcard.csv")

new = pd.read_csv("data/creditcard.csv")

check_drift(old, new)