import streamlit as st
import numpy as np
import joblib

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Student Exam Score Prediction")

hours = st.slider("Hours Studied", 0, 12, 5)
attendance = st.slider("Attendance", 0, 100, 75)
sleep = st.slider("Sleep Hours", 0, 12, 7)
previous = st.slider("Previous Scores", 0, 100, 60)
tutoring = st.slider("Tutoring Sessions", 0, 20, 5)
physical = st.slider("Physical Activity", 0, 10, 3)

if st.button("Predict"):
    data = np.array([[hours, attendance, sleep, previous, tutoring, physical]])

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)

    st.success(f"Predicted Exam Score: {prediction[0]:.2f}")