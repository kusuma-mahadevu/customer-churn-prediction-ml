import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")

st.set_page_config(page_title="Customer Purchase Predictor", layout="centered")

st.title("🛍️ Customer Purchase Prediction")
st.write("Enter customer details to predict purchase amount:")

# Inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)

income = st.number_input("Annual Income", min_value=1000.0, value=50000.0)

loyalty = st.number_input("Loyalty Score", min_value=0.0, max_value=10.0, value=5.0)

region = st.selectbox("Region", ["North", "South", "East", "West"])

frequency = st.number_input("Purchase Frequency", min_value=1, value=5)

# Predict
if st.button("Predict Purchase Amount"):

    input_df = pd.DataFrame({
        "age": [age],
        "annual_income": [income],
        "loyalty_score": [loyalty],
        "region": [region],
        "purchase_frequency": [frequency]
    })

    pred = model.predict(input_df)

    st.success(f"💰 Predicted Purchase Amount: ₹ {pred[0]:,.2f}")