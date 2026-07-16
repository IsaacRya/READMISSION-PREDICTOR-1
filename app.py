# streamlit_app.py
import streamlit as st
import pandas as pd
import joblib  # for loading your trained model

# -----------------------------
# 1. Load the pretrained model
# -----------------------------
# Make sure you saved your trained RandomForest model as 'rf_model.pkl'
# Example: joblib.dump(rf, 'rf_model.pkl')
model = joblib.load( "readmission_model.pkl")

# -----------------------------
# 2. App title
# -----------------------------
st.title("Hospital Readmission Predictor")
st.markdown("Predict the likelihood of a patient being readmitted within 30 days.")

# -----------------------------
# 3. User inputs for the six features
# -----------------------------
st.sidebar.header("Patient Information")

age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=30)
length_of_stay = st.sidebar.number_input("Length of Stay (days)", min_value=1, max_value=365, value=5)
systolic_bp = st.sidebar.number_input("Systolic Blood Pressure", min_value=50, max_value=250, value=120)
diastolic_bp = st.sidebar.number_input("Diastolic Blood Pressure", min_value=30, max_value=150, value=80)
cholesterol = st.sidebar.number_input("Cholesterol (mg/dL)", min_value=50, max_value=400, value=180)
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0)

# -----------------------------
# 4. Collect input into a DataFrame
# -----------------------------
input_data = pd.DataFrame({
    "age": [age],
    "length_of_stay": [length_of_stay],
    "systolic_bp": [systolic_bp],
    "diastolic_bp": [diastolic_bp],
    "cholesterol": [cholesterol],
    "bmi": [bmi]
})

# -----------------------------
# 5. Make prediction
# -----------------------------
if st.button("Predict Readmission Risk"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]  # probability for "Yes"

    # Display results
    st.subheader("Prediction Result")
    if prediction == "Yes" or prediction == 1:
        st.success(f"⚠️ The patient is likely to be readmitted within 30 days.")
    else:
        st.info(f"✅ The patient is unlikely to be readmitted within 30 days.")

    st.subheader("Prediction Probability")
    st.write(f"Probability of Readmission: {probability*100:.2f}%")