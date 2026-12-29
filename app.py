import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.model import ExperienceScaledLinear, RAW_COLS

ROOT = Path(__file__).parent
st.set_page_config(page_title="Driver Stress Predictor", page_icon="🚦")


@st.cache_resource
def load_model():
    params = json.load(open(ROOT / "results" / "parameters.json"))
    return ExperienceScaledLinear.from_params(params), params


st.title("🚦 Smart City Driver Stress Predictor")
st.caption("CEN 352 – Artificial Intelligence · Epoka University. "
           "Predicts a driver's stress index (0–100) from traffic, road and driver features. "
           "Trained on synthetic data.")

try:
    model, params = load_model()
except Exception as e:  # missing / corrupt model files
    st.error(f"Could not load the model: {e}")
    st.stop()

with st.sidebar:
    st.header("Scenario inputs")
    density = st.slider("Traffic density (vehicles/km)", 10, 120, 65)
    horn = st.slider("Horn events per minute", 0.0, 25.0, 9.0, 0.1)
    speed = st.slider("Average speed (km/h)", 10.0, 90.0, 54.0, 0.5)
    wait = st.slider("Signal wait time (s)", 5.0, 75.0, 37.0, 0.5)
    road = st.slider("Road quality (1 = poor, 10 = excellent)", 1.0, 10.0, 7.0, 0.1)
    weather = st.selectbox("Weather", ["Clear", "Rainy", "Foggy", "Hot"])
    exp = st.selectbox("Driver experience", ["Beginner", "Intermediate", "Expert"], index=1)

row = pd.DataFrame([{
    "traffic_density": density, "horn_events_per_min": horn, "avg_speed": speed,
    "signal_wait_time": wait, "road_quality_score": road,
    "weather_condition": weather, "driver_experience_level": exp}])[RAW_COLS]

try:
    pred = float(model.predict(row)[0])
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

level = "Low" if pred < 30 else "Moderate" if pred < 50 else "High" if pred < 70 else "Very high"
c1, c2 = st.columns(2)
c1.metric("Predicted stress index", f"{pred:.1f} / 100")
c2.metric("Stress level", level)
st.progress(min(max(pred / 100, 0.0), 1.0))

st.subheader("What drives this prediction?")
mult = params[f"mult_{exp}"]
contrib = pd.DataFrame({
    "feature": ["baseline", "traffic density", "horn events", "avg speed", "signal wait", "road quality"],
    "points": [params["intercept"],
               params["traffic_density"] * density, params["horn_events_per_min"] * horn,
               params["avg_speed"] * speed, params["signal_wait_time"] * wait,
               params["road_quality_score"] * road]})
contrib["points"] = (contrib["points"] * mult).round(2)
contrib.loc[0, "points"] = round(contrib.loc[0, "points"] + params[f"offset_{exp}"], 2)
st.bar_chart(contrib.set_index("feature"))
st.caption(f"Contributions are scaled by the experience multiplier for **{exp}** drivers (×{mult:.2f}). "
           "Typical model error (RMSE) ≈ 4.9 points. Weather had no measurable effect in the training data.")

with st.expander("Model parameters"):
    st.json(params)
