import streamlit as st
import pandas as pd

df = pd.read_csv("data/creditcard.csv")

st.title("Fraud Detection Dashboard")

st.write("Dataset shape:", df.shape)

fraud_rate = df["Class"].mean()

st.metric("Fraud Rate", fraud_rate)