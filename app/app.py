import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# --- LOAD MODEL ---
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

# --- PAGE CONFIG ---
st.set_page_config(page_title="Student Performance Predictor", layout="wide")

# --- CUSTOM CSS (THIS MAKES IT PREMIUM) ---
st.markdown("""
<style>
body {
    background: linear-gradient(to right, #eef2f3, #8e9eab);
}
.main {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 12px;
}
h1 {
    text-align: center;
    color: #2c3e50;
}
</style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.markdown("<h1>🎓 Student Performance Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Smart prediction using Machine Learning</p>", unsafe_allow_html=True)
st.write("---")

# --- INPUT SECTION ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("📌 Personal Details")
    age = st.number_input("Age", 10, 25, 18)
    gender = st.selectbox("Gender", ["Male", "Female"])
    student_class = st.slider("Class", 1, 12, 6)

with col2:
    st.subheader("📚 Study Details")
    study_hours = st.slider("Study Hours Per Day", 0.0, 12.0, 4.0)
    attendance = st.slider("Attendance (%)", 0, 100, 75)
    prev_score = st.slider("Previous Score", 0, 100, 60)

st.subheader("🌐 Background")
col3, col4, col5 = st.columns(3)

with col3:
    parental_edu = st.selectbox("Parental Education", ["High School", "Bachelor", "Master", "PhD"])

with col4:
    internet = st.selectbox("Internet Access", ["Yes", "No"])

with col5:
    extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])

st.write("")
predict_btn = st.button("🚀 Predict Performance")

# --- PREDICTION ---
if predict_btn:

    input_data = pd.DataFrame({
        'Age': [age],
        'Gender': [gender],
        'Class': [student_class],
        'Study_Hours_Per_Day': [study_hours],
        'Attendance_Percentage': [attendance],
        'Parental_Education': [parental_edu],
        'Internet_Access': [internet],
        'Extracurricular_Activities': [extracurricular],
        'Previous_Year_Score': [prev_score]
    })

    prediction = model.predict(input_data)[0]

    st.write("---")
    st.markdown("## 📊 Prediction Result")

    colA, colB = st.columns(2)

    with colA:
        st.metric("Predicted Percentage", f"{prediction:.2f}%")

        if prediction >= 75:
            st.success("Excellent Performance 🚀")
        elif prediction >= 50:
            st.warning("Average Performance ⚠️")
        else:
            st.error("Needs Improvement 📉")

    # --- GRAPH (THIS ADDS PREMIUM FEEL) ---
    with colB:
        st.subheader("📈 Performance Comparison")

        labels = ["Predicted", "Average (60)", "Top (90)"]
        values = [prediction, 60, 90]

        fig, ax = plt.subplots()
        ax.bar(labels, values)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Percentage")

        st.pyplot(fig)