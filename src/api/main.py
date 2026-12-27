from fastapi import FastAPI, HTTPException

from src.api.schemas import PlateFeatures

app = FastAPI(title="DefectPredict API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(plate: PlateFeatures):
    raise HTTPException(status_code=503, detail="Modèle non disponible")