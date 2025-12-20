import streamlit as st
import pandas as pd
import pickle
import os
import plotly.express as px


st.set_page_config(page_title="Heart Disease Risk Predictor", layout="centered")

# THRESHOLD = 0.57  # from your report
threshold = st.slider(
    "Decision threshold (ROC tradeoff)",
    min_value=0.1,
    max_value=0.9,
    value=0.57,
    step=0.01
)
st.caption(
    "Adjusts the probability cutoff used to classify risk. "
    "Lower values favor sensitivity; higher values favor specificity."
)

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    with open(model_path, "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("Heart Disease Risk Predictor")
st.caption("Logistic Regression (interpretable baseline). Educational use only.")

st.markdown("### Enter patient features")

# NOTE: These must match column names in your training CSV.
# If your CSV column names differ, update these keys to match EXACTLY.
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex", ["Male", "Female"])
exercise_angina = st.selectbox("Exercise-induced angina", ["Y", "N"])
oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=-5.0, max_value=10.0, value=1.0, step=0.1)

# Optional common fields (include only if they exist in your dataset)
maxhr = st.number_input("Max Heart Rate (MaxHR)", min_value=1, max_value=250, value=140)
smoking_status = st.selectbox("Smoking status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

# Build a single-row dataframe with the SAME feature names as training data
# Update these column names to match your dataset exactly.
# Build full feature row with defaults
# Start with defaults for ALL features
row = {
    "Age": age,
    "Sex": sex,
    "ExerciseAngina": exercise_angina,
    "Oldpeak": oldpeak,
    "MaxHR": maxhr,
    "smoking_status": smoking_status,

    "RestingBP": 120,
    "Cholesterol": 200,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "ChestPainType": "ATA",
    "ST_Slope": "Up",

    "avg_glucose_level": 100,
    "bmi": 25,

    "hypertension": 0,
    "stroke": 0,
    "Ob": 0,

    "ever_married": "Yes",
    "Residence_type": "Urban",
    "work_type": "Private"
}

row = pd.DataFrame([row])

st.markdown("---")

if st.button("Predict Risk"):
    try:
        prob = model.predict_proba(row)[0, 1]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    st.metric("Predicted probability of heart disease", f"{prob:.3f}")
    fig = px.bar(
        x=["No Heart Disease", "Heart Disease"],
        y=[1 - prob, prob],
        labels={"x": "Outcome", "y": "Probability"},
        title="Predicted Risk Distribution",
        text_auto=".2f"
    )
    
    fig.update_layout(yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    label = "High risk" if prob >= threshold else "Lower risk"
    st.write(f"**Classification @ threshold {threshold:.2f}: {label}**")

    st.info(
        "Interpretation: Higher probability indicates higher modeled risk. "
        "Use as a screening aid, not a diagnosis."
    )