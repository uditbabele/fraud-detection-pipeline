import pandas as pd

def load_data(path):

    df = pd.read_csv(path)

    print("Dataset shape:", df.shape)

    return df


if __name__ == "__main__":

    df = load_data("data/creditcard.csv")

    print(df.head())