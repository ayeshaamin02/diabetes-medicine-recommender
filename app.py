from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/best_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")
ENCODER_PATH = Path("models/label_encoder.pkl")

NUMERIC_FEATURES = [
    "age",
    "bmi",
    "hba1c",
    "fasting_glucose",
    "systolic_bp",
    "diastolic_bp",
]

BINARY_FEATURES = [
    "has_ckd",
    "has_cvd",
    "is_obese",
    "on_metformin",
]


def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not ENCODER_PATH.exists():
        st.error("Model files are missing. Run `python generate_data.py` and `python train.py` first.")
        st.stop()

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    return model, scaler, label_encoder


def build_feature_frame(values, scaler):
    raw = pd.DataFrame([values])
    scaled_numeric = scaler.transform(raw[NUMERIC_FEATURES])
    scaled_numeric_df = pd.DataFrame(scaled_numeric, columns=NUMERIC_FEATURES)
    binary_df = raw[BINARY_FEATURES].reset_index(drop=True)
    return pd.concat([scaled_numeric_df, binary_df], axis=1)


def explain_prediction(values, prediction):
    reasons = []

    if values["hba1c"] >= 11.5:
        reasons.append("HbA1c is very high.")
    if values["systolic_bp"] >= 180:
        reasons.append("Systolic blood pressure is very high.")
    if values["hba1c"] >= 10 or values["fasting_glucose"] >= 250:
        reasons.append("Glucose values suggest poor glycemic control.")
    if values["has_ckd"] == 1:
        reasons.append("Chronic kidney disease is present.")
    if values["has_cvd"] == 1:
        reasons.append("Cardiovascular disease is present.")
    if values["bmi"] >= 30:
        reasons.append("BMI is in the obesity range.")
    if values["hba1c"] >= 6.5:
        reasons.append("HbA1c is in the diabetes range.")

    if not reasons:
        reasons.append("Values are closer to the lower-risk synthetic examples.")

    return (
        f"The model predicted **{prediction}** based on patterns learned from synthetic data. "
        + " ".join(reasons)
    )


st.set_page_config(
    page_title="Diabetes Medicine Recommender",
    page_icon=":medical_symbol:",
    layout="centered",
)

st.title("Diabetes Medicine Recommender")
st.subheader("Educational Type 2 Diabetes therapy-class prototype")

st.warning(
    "Safety disclaimer: This app is NOT medical advice, NOT a diagnostic tool, "
    "and NOT a substitute for a licensed clinician. It uses synthetic data and "
    "simple educational rules only."
)

model, scaler, label_encoder = load_artifacts()

st.markdown("### Patient inputs")

age = st.slider("Age", 30, 85, 55)
bmi = st.slider("BMI", 18.0, 52.0, 31.0, step=0.1)
hba1c = st.slider("HbA1c (%)", 5.0, 13.5, 8.0, step=0.1)
fasting_glucose = st.slider("Fasting glucose (mg/dL)", 75, 380, 170)
systolic_bp = st.slider("Systolic blood pressure (mmHg)", 90, 210, 132)
diastolic_bp = st.slider("Diastolic blood pressure (mmHg)", 55, 125, 82)

has_ckd = st.checkbox("Has chronic kidney disease (CKD)")
has_cvd = st.checkbox("Has cardiovascular disease (CVD)")
on_metformin = st.checkbox("Already on metformin")
is_obese = int(bmi >= 30)

values = {
    "age": age,
    "bmi": bmi,
    "hba1c": hba1c,
    "fasting_glucose": fasting_glucose,
    "systolic_bp": systolic_bp,
    "diastolic_bp": diastolic_bp,
    "has_ckd": int(has_ckd),
    "has_cvd": int(has_cvd),
    "is_obese": is_obese,
    "on_metformin": int(on_metformin),
}

st.caption(f"Obesity flag used by the model: {'Yes' if is_obese else 'No'}")

if st.button("Predict therapy class"):
    model_input = build_feature_frame(values, scaler)
    encoded_prediction = model.predict(model_input)[0]
    prediction = label_encoder.inverse_transform([encoded_prediction])[0]

    st.markdown("### Recommendation class")
    st.success(prediction)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[0]
        confidence = probabilities.max()
        st.metric("Model confidence", f"{confidence:.1%}")

        probability_table = pd.DataFrame(
            {
                "Treatment class": label_encoder.classes_,
                "Probability": probabilities,
            }
        ).sort_values(by="Probability", ascending=False)

        st.markdown("### Top predicted classes")
        st.dataframe(
            probability_table.head(3),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("### Simple explanation")
    st.write(explain_prediction(values, prediction))
