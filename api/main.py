
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

# Resolve project directory independently of the runtime environment
PROJECT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT / "models" / "best_xgboost_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]
model_version = bundle["model_version"]

app = FastAPI(
    title="Retail Demand Forecasting API",
    description="Weekly SKU-level sales forecasting",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Retail Demand Forecasting API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_version": model_version
    }


@app.post("/predict")
def predict(payload: dict):

    missing = [f for f in features if f not in payload]

    if missing:
        raise HTTPException(
            status_code=400,
            detail={"missing_features": missing}
        )

    try:
        input_data = pd.DataFrame(
            [[float(payload[f]) for f in features]],
            columns=features
        )

        prediction = model.predict(input_data)[0]
        prediction = max(0.0, float(prediction))

        return {
            "model_version": model_version,
            "predicted_sales_qty": round(prediction, 2),
            "unit": "units",
            "status": "success"
        }

    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
