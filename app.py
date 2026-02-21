import streamlit as st
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Smart Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# -------------------------------
# Load Model
# -------------------------------
model = joblib.load("fraud_model.pkl")

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("Fraud Detection System")
st.sidebar.markdown("""
This system detects fraudulent credit card transactions  
using Machine Learning (XGBoost).

**Model Used:** XGBoost  
**Imbalance Handling:** SMOTE  
**Explainability:** SHAP
""")

st.sidebar.markdown("---")
st.sidebar.info("Developed by Sai Nikhil ")

# -------------------------------
# Main Title
# -------------------------------
st.title("Smart Financial Fraud Detection System")
st.markdown("Detect suspicious transactions using AI-powered risk scoring.")

# -------------------------------
# Input Section
# -------------------------------
st.header("Enter Transaction Details")

col1, col2 = st.columns(2)

with col1:
    time = st.number_input("Transaction Time")
    amount = st.number_input("Transaction Amount")

with col2:
    features = []
    for i in range(1, 29):
        value = st.number_input(f"V{i}", format="%.6f")
        features.append(value)

# -------------------------------
# Prediction Section
# -------------------------------
if st.button("🔍 Predict Fraud"):

    input_data = np.array([[time] + features + [amount]])

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")
    st.metric("Fraud Probability", f"{probability:.4f}")

    threshold = 0.30

    if probability > threshold:
        st.error("🚨 High Risk - Fraud Detected!")
    else:
        st.success("✅ Safe Transaction")

    st.progress(float(probability))

    # -------------------------------
    # SHAP Explanation
    # -------------------------------
    st.subheader("📈 Feature Impact Analysis")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots()
    shap.summary_plot(shap_values, input_data, show=False)
    st.pyplot(fig)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("© 2026 Smart Fraud Detection System")