
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.data_prep import EXPECTED_FEATURES


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
)

ml_models = {}


# Load model once at application startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at: {MODEL_PATH}")

    with open(MODEL_PATH, "rb") as f:
        ml_models["model"] = pickle.load(f)

    print(f"Model loaded successfully from {MODEL_PATH}")

    yield

    ml_models.clear()


# FastAPI application
app = FastAPI(
    title="War Room Real Estate Pricing API",
    version="1.0.0",
    lifespan=lifespan
)


# Input validation schema
class HousingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(..., gt=0)
    HouseAge: float = Field(..., gt=0)
    AveRooms: float = Field(..., gt=0)
    AveBedrms: float = Field(..., gt=0)
    Population: float = Field(..., gt=0)
    AveOccup: float = Field(..., gt=0)
    Latitude: float = Field(..., ge=-90, le=90)
    Longitude: float = Field(..., ge=-180, le=180)


# Health endpoint
@app.get("/health")
async def health_check():
    if "model" not in ml_models:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    return {
        "status": "healthy",
        "model_loaded": True
    }


# Prediction endpoint
@app.post("/predict")
async def predict(features: HousingFeatures):

    if "model" not in ml_models:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    try:
        input_data = pd.DataFrame(
            [features.model_dump()],
            columns=EXPECTED_FEATURES
        )

        model = ml_models["model"]
        prediction = float(model.predict(input_data)[0])

        return {
            "predicted_house_value": round(prediction, 4),
            "estimated_price_usd": round(prediction * 100000, 2),
            "currency_unit": "100k USD",
            "model_version": "1.0.0"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )
