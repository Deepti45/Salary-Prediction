
import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("salary_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Salary Prediction", page_icon="💼")

st.title("💼 Salary Prediction Web App")
st.write("This app predicts **Salary** based on **Years of Experience** using a Linear Regression model.")

# User input
years_exp = st.number_input("Enter Years of Experience:", min_value=0.0, max_value=50.0, step=0.1)

if st.button("Predict Salary"):
    prediction = model.predict([[years_exp]])
    st.success(f"Predicted Salary: ₹ {prediction[0]:,.2f}")

# Upload dataset for batch predictions
st.subheader("📂 Upload your dataset for bulk prediction")
uploaded_file = st.file_uploader("Upload a CSV file with column 'YearsExperience'", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:", data.head())
    preds = model.predict(data[["YearsExperience"]])
    data["PredictedSalary"] = preds
    st.write("Predictions:", data)
    st.download_button("Download Predictions", data.to_csv(index=False), "predictions.csv")