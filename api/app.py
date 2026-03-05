from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.get("/")
def home():
    return {"message": "Fraud Detection API"}


@app.post("/predict")
def predict(transaction: list):

    data = np.array(transaction).reshape(1, -1)

    data = scaler.transform(data)

    score = model.predict_proba(data)[0][1]

    return {"fraud_score": float(score)}