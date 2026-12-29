from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from src.api.schemas import FEATURES, PlateFeatures
from src.monitoring.metrics import (
    PredictionTimer,
    export_metrics,
    record_api_request,
    record_error,
    record_prediction,
)

CLASSES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
MODEL_VERSION = "XGB_Reg_27_SqrtBalanced"
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "best_model" / "model.joblib"

model = joblib.load(MODEL_PATH)
app = FastAPI(title="DefectPredict API")


@app.middleware("http")
async def count_requests(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/health", "/predict"):
        record_api_request(request.url.path, request.method, response.status_code)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(plate: PlateFeatures):
    try:
        with PredictionTimer() as timer:
            data = pd.DataFrame([plate.model_dump()], columns=FEATURES)
            probabilities = model.predict_proba(data)[0]
            index = int(probabilities.argmax())
    except Exception:
        record_error()
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction")

    record_prediction(CLASSES[index], timer.elapsed, MODEL_VERSION)
    return {
        "predicted_index": index,
        "predicted_label": CLASSES[index],
        "probabilities": {name: float(p) for name, p in zip(CLASSES, probabilities)},
    }


@app.get("/metrics")
def metrics():
    content, content_type = export_metrics()
    return Response(content=content, media_type=content_type)