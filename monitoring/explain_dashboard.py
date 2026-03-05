import streamlit as st
import shap
import joblib
import pandas as pd

st.title("Fraud Detection Explainability")

model = joblib.load("models/model.pkl")

df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class",axis=1)

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)

st.write("Feature Importance")

st.pyplot(shap.summary_plot(shap_values,X))