import streamlit as st
import tensorflow as tf
import joblib
import numpy as np

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("final_model.keras", compile=False)

# Load scaler
@st.cache_resource
def load_scaler():
    return joblib.load("scaler.pkl")

model = load_model()
scaler = load_scaler()

st.title("❤️ Heart Disease Prediction System")

st.write("Enter patient details:")

# Example inputs (adjust based on dataset)
age = st.number_input("Age")
sex = st.number_input("Sex (0=Female, 1=Male)")
cp = st.number_input("Chest Pain Type")
trestbps = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.number_input("Fasting Blood Sugar")
restecg = st.number_input("Rest ECG")
thalach = st.number_input("Max Heart Rate")
exang = st.number_input("Exercise Induced Angina")
oldpeak = st.number_input("Oldpeak")
slope = st.number_input("Slope")
ca = st.number_input("CA")
thal = st.number_input("Thal")

if st.button("Predict"):
    data = np.array([[age, sex, cp, trestbps, chol, fbs,
                      restecg, thalach, exang, oldpeak,
                      slope, ca, thal]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0][0] > 0.5:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")