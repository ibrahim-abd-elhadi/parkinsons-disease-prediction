"""Streamlit demo: Parkinson's disease risk from a patient's clinical profile.

Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from parkinsons.data import add_features  # noqa: E402

st.set_page_config(page_title="Parkinson's Risk Predictor", page_icon="🧠", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "model.joblib")


bundle = load_bundle()
model, features, threshold = bundle["model"], bundle["features"], bundle["threshold"]

st.title("🧠 Parkinson's Disease Risk Predictor")
st.caption(
    "XGBoost model trained on a synthetic clinical dataset (2,105 patients). "
    "For education only, not a medical device."
)

yes_no = {"No": 0, "Yes": 1}
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Demographics & lifestyle")
    age = st.slider("Age", 50, 90, 70)
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    ethnicity = st.selectbox("Ethnicity", ["Caucasian", "African American", "Asian", "Other"])
    education = st.selectbox("Education", ["None", "High school", "Bachelor's", "Higher"])
    bmi = st.slider("BMI", 15.0, 40.0, 27.0, 0.1)
    smoking = st.radio("Smoker", list(yes_no), horizontal=True)
    alcohol = st.slider("Alcohol (units/week)", 0.0, 20.0, 10.0, 0.5)
    activity = st.slider("Physical activity (hours/week)", 0.0, 10.0, 5.0, 0.5)
    diet = st.slider("Diet quality (0-10)", 0.0, 10.0, 5.0, 0.5)
    sleep = st.slider("Sleep quality (4-10)", 4.0, 10.0, 7.0, 0.5)

with c2:
    st.subheader("Clinical assessments")
    updrs = st.slider("UPDRS (0-199, higher = worse)", 0.0, 199.0, 100.0, 1.0)
    moca = st.slider("MoCA (0-30, lower = worse)", 0.0, 30.0, 15.0, 0.5)
    functional = st.slider("Functional assessment (0-10, lower = worse)", 0.0, 10.0, 5.0, 0.1)
    st.subheader("Vitals & labs")
    sys_bp = st.slider("Systolic BP", 90, 180, 133)
    dia_bp = st.slider("Diastolic BP", 60, 120, 90)
    chol_total = st.slider("Total cholesterol", 150.0, 300.0, 225.0)
    chol_ldl = st.slider("LDL", 50.0, 200.0, 125.0)
    chol_hdl = st.slider("HDL", 20.0, 100.0, 60.0)
    trig = st.slider("Triglycerides", 50.0, 400.0, 225.0)

with c3:
    st.subheader("Symptoms")
    symptoms = {s: st.checkbox(label) for s, label in [
        ("Tremor", "Tremor"), ("Rigidity", "Rigidity"), ("Bradykinesia", "Bradykinesia (slowness)"),
        ("PosturalInstability", "Postural instability"), ("SpeechProblems", "Speech problems"),
        ("SleepDisorders", "Sleep disorders"), ("Constipation", "Constipation"),
    ]}
    st.subheader("Medical history")
    history = {h: st.checkbox(label) for h, label in [
        ("FamilyHistoryParkinsons", "Family history of Parkinson's"),
        ("TraumaticBrainInjury", "Traumatic brain injury"), ("Hypertension", "Hypertension"),
        ("Diabetes", "Diabetes"), ("Depression", "Depression"), ("Stroke", "Stroke"),
    ]}

row = {
    "Age": age, "Gender": int(gender == "Female"),
    "Ethnicity": ["Caucasian", "African American", "Asian", "Other"].index(ethnicity),
    "EducationLevel": ["None", "High school", "Bachelor's", "Higher"].index(education),
    "BMI": bmi, "Smoking": yes_no[smoking], "AlcoholConsumption": alcohol, "PhysicalActivity": activity,
    "DietQuality": diet, "SleepQuality": sleep, "SystolicBP": sys_bp, "DiastolicBP": dia_bp,
    "CholesterolTotal": chol_total, "CholesterolLDL": chol_ldl, "CholesterolHDL": chol_hdl,
    "CholesterolTriglycerides": trig, "UPDRS": updrs, "MoCA": moca, "FunctionalAssessment": functional,
    **{k: int(v) for k, v in symptoms.items()}, **{k: int(v) for k, v in history.items()},
}
X = add_features(pd.DataFrame([row]))[features]
proba = float(model.predict_proba(X)[0, 1])

st.divider()
left, right = st.columns([1, 2])
with left:
    st.metric("Estimated probability of Parkinson's", f"{proba:.1%}")
    if proba >= threshold:
        st.error(f"Above the decision threshold ({threshold:.2f}): consistent with Parkinson's")
    else:
        st.success(f"Below the decision threshold ({threshold:.2f}): not consistent with Parkinson's")
with right:
    st.markdown("**Why this prediction?** Features that pushed the score up (red) or down (blue):")
    explanation = shap.TreeExplainer(model)(X)
    fig = plt.figure()
    shap.plots.waterfall(explanation[0], max_display=10, show=False)
    st.pyplot(fig, clear_figure=True)
