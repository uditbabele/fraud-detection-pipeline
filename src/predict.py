import joblib
import numpy as np

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict(transaction):

    transaction = np.array(transaction).reshape(1, -1)

    transaction = scaler.transform(transaction)

    score = model.predict_proba(transaction)[0][1]

    return score