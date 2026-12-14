"""Loading, validation and feature engineering for the Parkinson's dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "parkinsons_disease_data.csv"

TARGET = "Diagnosis"
ID_COLUMNS = ["PatientID", "DoctorInCharge"]

DEMOGRAPHIC = ["Age", "Gender", "Ethnicity", "EducationLevel"]
LIFESTYLE = ["BMI", "Smoking", "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality"]
MEDICAL_HISTORY = [
    "FamilyHistoryParkinsons", "TraumaticBrainInjury", "Hypertension",
    "Diabetes", "Depression", "Stroke",
]
CLINICAL_MEASUREMENTS = [
    "SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL",
    "CholesterolHDL", "CholesterolTriglycerides",
]
# Clinician-administered assessment scores. They carry most of the signal, so the
# training script also reports a model trained without them (a "screening" model).
ASSESSMENT_SCORES = ["UPDRS", "MoCA", "FunctionalAssessment"]
SYMPTOMS = [
    "Tremor", "Rigidity", "Bradykinesia", "PosturalInstability",
    "SpeechProblems", "SleepDisorders", "Constipation",
]
RAW_FEATURES = (
    DEMOGRAPHIC + LIFESTYLE + MEDICAL_HISTORY + CLINICAL_MEASUREMENTS + ASSESSMENT_SCORES + SYMPTOMS
)
ENGINEERED_FEATURES = ["HighBP", "HighCholesterol", "MotorSymptomCount", "NonMotorSymptomCount"]
FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and run basic integrity checks."""
    df = pd.read_csv(path)
    missing = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if df.duplicated(subset="PatientID").any():
        raise ValueError("Duplicate PatientID values found")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically motivated features. Pure function: returns a new frame."""
    out = df.copy()
    out["HighBP"] = ((out["SystolicBP"] >= 140) | (out["DiastolicBP"] >= 90)).astype(int)
    out["HighCholesterol"] = (out["CholesterolTotal"] > 200).astype(int)
    out["MotorSymptomCount"] = out[["Tremor", "Rigidity", "Bradykinesia", "PosturalInstability"]].sum(axis=1)
    out["NonMotorSymptomCount"] = out[["SpeechProblems", "SleepDisorders", "Constipation"]].sum(axis=1)
    return out


def load_dataset(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model matrix X (raw + engineered features) and target y."""
    df = add_features(load_raw(path))
    return df[FEATURES], df[TARGET]
