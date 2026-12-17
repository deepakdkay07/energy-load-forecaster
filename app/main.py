from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
from pathlib import Path

print("Start")
BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(title="Household Energy Load Forecaster API", version="1.0.0")

# --- Load Artifacts ---
artifacts = joblib.load(BASE_DIR/"model/energy_ensemble_artifacts.joblib")
xgb_model = artifacts["xgb"]
lgb_model = artifacts["lgb"]
scaler = artifacts["scaler"]
feature_cols = artifacts["feature_cols"]
weights = artifacts["weights"]
SEQ_LEN = artifacts["seq_len"]


class EnergyLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


lstm_model = EnergyLSTM(input_dim=len(feature_cols))
lstm_model.load_state_dict(torch.load(BASE_DIR/"model/energy_lstm.pt", map_location="cpu"))
lstm_model.eval()


class ForecastRequest(BaseModel):
    # Expects a 24-hour sequence of 16-feature rows to predict the next hour
    sequence: list[list[float]] = Field(
        ..., description=f"24 hourly timesteps, each with {len(feature_cols)} features in exact model order"
    )


class ForecastResponse(BaseModel):
    ensemble_kw: float
    xgb_kw: float
    lgb_kw: float
    lstm_kw: float


@app.get("/health")
def health_check():
    return {"status": "healthy", "models_loaded": ["xgboost", "lightgbm", "pytorch_lstm"]}


@app.post("/predict", response_model=ForecastResponse)
def predict_load(req: ForecastRequest):
    arr = np.array(req.sequence, dtype=np.float32)
    if arr.shape != (SEQ_LEN, len(feature_cols)):
        raise HTTPException(
            status_code=400,
            detail=f"Expected shape ({SEQ_LEN}, {len(feature_cols)}), got {arr.shape}",
        )

    latest_row = arr[-1:]
    xgb_pred = float(xgb_model.predict(latest_row)[0])
    lgb_pred = float(lgb_model.predict(latest_row)[0])

    scaled_seq = scaler.transform(arr).reshape(1, SEQ_LEN, len(feature_cols))
    with torch.no_grad():
        lstm_pred = float(lstm_model(torch.tensor(scaled_seq, dtype=torch.float32)).item())

    ensemble_pred = (
        weights["xgb"] * xgb_pred + weights["lgb"] * lgb_pred + weights["lstm"] * lstm_pred
    )
    return ForecastResponse(
        ensemble_kw=round(ensemble_pred, 4),
        xgb_kw=round(xgb_pred, 4),
        lgb_kw=round(lgb_pred, 4),
        lstm_kw=round(lstm_pred, 4),
    )

print("End")    

