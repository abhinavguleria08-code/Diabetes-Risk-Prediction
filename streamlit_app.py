from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

st.set_page_config(page_title="Diabetes Risk Estimator", page_icon="🩺", layout="centered")

FEATURES = ["age", "bmi", "glucose", "blood_pressure", "physical_activity", "family_history", "smoker"]
REQUIRED = FEATURES + ["diabetic"]

st.title("Diabetes Risk Estimator")
st.caption("An interactive demonstration using the XGBoost model from your notebook.")
st.info("This tool is for learning purposes only. It does not diagnose diabetes or replace advice from a qualified healthcare professional.")


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df = df[REQUIRED].drop_duplicates().copy()
    df["glucose"] = pd.to_numeric(
        df["glucose"].astype(str).str.replace("mg/dL", "", regex=False).str.strip(),
        errors="coerce",
    )
    for col in ["age", "bmi", "blood_pressure"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[df["bmi"] > 80, "bmi"] = df.loc[df["bmi"] > 80, "bmi"] / 10
    if df["blood_pressure"].notna().any():
        df["blood_pressure"] = df["blood_pressure"].fillna(df["blood_pressure"].median())

    def normalize(series):
        return series.astype(str).str.strip().str.lower()

    df["physical_activity"] = normalize(df["physical_activity"]).replace({"med": "medium"})
    df["family_history"] = normalize(df["family_history"]).replace({"y": "yes", "n": "no"})
    df["smoker"] = normalize(df["smoker"]).replace({"y": "yes", "n": "no"})
    df["diabetic"] = normalize(df["diabetic"]).replace({"y": "yes", "n": "no"})
    maps = {
        "physical_activity": {"low": 0, "medium": 1, "high": 2},
        "family_history": {"no": 0, "yes": 1},
        "smoker": {"no": 0, "yes": 1},
        "diabetic": {"no": 0, "yes": 1},
    }
    for col, mapping in maps.items():
        df[col] = df[col].map(mapping)
    return df.dropna(subset=REQUIRED).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_and_prepare(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO
    return clean_data(pd.read_csv(BytesIO(file_bytes)))


@st.cache_resource(show_spinner="Training the XGBoost model…")
def train_model(data: pd.DataFrame):
    X = data[FEATURES]
    y = data["diabetic"].astype(int)
    if y.nunique() != 2:
        raise ValueError("The diabetic column must contain both Yes and No examples.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        random_state=42, eval_metric="logloss", n_jobs=1,
    )
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    model.fit(X, y)
    return model, score


uploaded = st.file_uploader("Upload your diabetes_risk.csv file", type=["csv"])
if uploaded is not None:
    csv_bytes = uploaded.getvalue()
else:
    local_csv = Path(__file__).with_name("diabetes_risk.csv")
    if local_csv.exists():
        csv_bytes = local_csv.read_bytes()
        st.caption("Using diabetes_risk.csv from the same folder as this app.")
    else:
        st.warning("Upload diabetes_risk.csv to train the model and start using the estimator.")
        st.stop()

try:
    data = load_and_prepare(csv_bytes)
    if len(data) < 10:
        raise ValueError("At least 10 complete, unique rows are needed to train the model.")
    model, test_accuracy = train_model(data)
except Exception as exc:
    st.error(f"Could not prepare the dataset: {exc}")
    st.stop()

m1, m2 = st.columns(2)
m1.metric("Training records", f"{len(data):,}")
m2.metric("Holdout accuracy", f"{test_accuracy:.1%}")
st.caption("Holdout accuracy is an evaluation metric, not a measure of an individual's health.")

st.subheader("Enter health details")
with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", min_value=1, max_value=120, value=50)
    bmi = c2.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0, step=0.1)
    glucose = c1.number_input("Glucose (mg/dL)", min_value=20, max_value=600, value=100)
    blood_pressure = c2.number_input("Blood pressure", min_value=30.0, max_value=250.0, value=80.0, step=1.0)
    activity_label = st.selectbox("Physical activity", ["Low", "Medium", "High"])
    yes_no = ["No", "Yes"]
    family_label = st.selectbox("Family history of diabetes", yes_no)
    smoker_label = st.selectbox("Smoker", yes_no)
    submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

if submitted:
    activity = {"Low": 0, "Medium": 1, "High": 2}[activity_label]
    family = 1 if family_label == "Yes" else 0
    smoker = 1 if smoker_label == "Yes" else 0
    person = pd.DataFrame([{
        "age": age, "bmi": bmi, "glucose": glucose,
        "blood_pressure": blood_pressure, "physical_activity": activity,
        "family_history": family, "smoker": smoker,
    }], columns=FEATURES)
    probability = float(model.predict_proba(person)[0][1])
    predicted = int(model.predict(person)[0])
    st.subheader("Estimate")
    st.metric("Model-estimated probability", f"{probability:.1%}")
    st.progress(probability)
    if predicted == 1:
        st.warning("The model classifies this entry as higher risk based on its training data.")
    else:
        st.success("The model classifies this entry as lower risk based on its training data.")
    st.caption("This estimate reflects patterns in the supplied dataset and is not a medical result.")
