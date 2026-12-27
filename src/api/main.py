from fastapi import FastAPI, HTTPException, Request, Response

from src.api.schemas import PlateFeatures
from src.monitoring.metrics import export_metrics, record_api_request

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
    raise HTTPException(status_code=503, detail="Modèle non disponible")


@app.get("/metrics")
def metrics():
    content, content_type = export_metrics()
    return Response(content=content, media_type=content_type)