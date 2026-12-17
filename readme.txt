⚡ End-to-End Household Energy Load Forecaster

An end-to-end machine learning and deep learning forecasting service that predicts next-hour household active power consumption (Global_active_power in kW) using an Optuna-tuned weighted ensemble of XGBoost, LightGBM, and a PyTorch LSTM, served via FastAPI, visualized with Streamlit, and containerized with Docker.

🏗️ System Architecture

Show Code
Download diagram SVG

📊 Model Benchmarks (Holdout Test Set)

All models were trained and evaluated on strict chronological splits to prevent temporal data leakage and benchmarked against a 24-hour persistence baseline (predicting the exact same hour from the previous day).

Model	MAE (kW)	RMSE (kW)	Improvement vs. Baseline (MAE)
Baseline (24h Persistence Lag)
	0.5114	0.7596	—
PyTorch LSTM (2-Layer, 24h Window)
	0.3944	0.5755	+22.9%
Optuna XGBoost
	0.3248	0.4672	+36.5%
Optuna LightGBM
	0.3244	0.4669	+36.6%
Weighted Ensemble (XGB + LGB + LSTM)
	0.3236	0.4655	+36.7%


🛠️ Tech Stack

• Data & Feature Engineering: Python, Pandas, NumPy, Parquet
• Modeling & Tuning: XGBoost, LightGBM, PyTorch, Scikit-learn, Optuna
• Backend & Validation: FastAPI, Uvicorn, Pydantic
• Frontend: Streamlit
• Containerization: Docker

📂 Project Structure

Show Code
Download diagram SVG

🚀 Quick Start


Option 1: Run with Docker (Recommended)

1. Build the Docker image:bash
docker build -t energy-forecaster .
Use code with caution.
2. Run the container:bash
docker run -p 8000:8000 -p 8501:8501 energy-forecaster
Use code with caution.
3. Access the services:
	• Streamlit Dashboard: http://localhost:8501
	• FastAPI Swagger Docs: http://localhost:8000/docs

Option 2: Run Locally

1. Install dependencies:bash
pip install -r requirements.txt
pip install torch --index-url https://pytorch.org
Use code with caution.
2. Start the FastAPI backend:bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
Use code with caution.
3. Start the Streamlit frontend (in a separate terminal):bash
streamlit run frontend/streamlit_app.py
Use code with caution.

🔌 API Usage Example

Endpoint: POST /predict
Accepts a 24-hour lookback window (24 timesteps × 16 engineered features) and returns individual model predictions alongside the weighted ensemble forecast.
bash
curl -X GET "http://localhost:8000/health"
Use code with caution.
Sample Response (/predict):
json
{
  "ensemble_kw": 1.4821,
  "xgb_kw": 1.4910,
  "lgb_kw": 1.4785,
  "lstm_kw": 1.4715
}
Use code with caution.

📌 Dataset Attribution

• Source: UCI Individual Household Electric Power Consumption Dataset
• Details: 2,075,259 minute-level smart-meter measurements collected between December 2006 and November 2010, cleaned for sensor dropouts (?) and resampled to hourly intervals.