import joblib
import pandas as pd
import requests
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Energy Load Forecaster", layout="wide")
st.title("⚡ Household Energy Load Forecaster (XGBoost + LightGBM + LSTM)")

artifacts = joblib.load(BASE_DIR/"model/energy_ensemble_artifacts.joblib")
feature_cols = artifacts["feature_cols"]
df = pd.read_csv(BASE_DIR/"frontend/sample_test_data.csv", index_col=0)

API_URL = st.sidebar.text_input("FastAPI Endpoint", "http://localhost:8000/predict")
idx = st.slider("Select Test Timestamp Index", min_value=24, max_value=len(df) - 1, value=100)

window_df = df.iloc[idx - 24 : idx]
actual_kw = float(df.iloc[idx]["Global_active_power"])
timestamp = df.index[idx]

st.subheader(f"Forecast Target Timestamp: `{timestamp}`")

if st.button("Run Ensemble Forecast", type="primary"):
    payload = {"sequence": window_df[feature_cols].values.tolist()}
    res = requests.post(API_URL, json=payload, timeout=10)
    if res.status_code == 200:
        data = res.json()
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Actual Load", f"{actual_kw:.3f} kW")
        c2.metric("Ensemble Pred", f"{data['ensemble_kw']:.3f} kW", delta=f"{data['ensemble_kw'] - actual_kw:+.3f} kW")
        c3.metric("XGBoost", f"{data['xgb_kw']:.3f} kW")
        c4.metric("LightGBM", f"{data['lgb_kw']:.3f} kW")
        c5.metric("PyTorch LSTM", f"{data['lstm_kw']:.3f} kW")

        st.line_chart(window_df[["Global_active_power", "lag_24h"]])
    else:
        st.error(f"API Error: {res.text}")

