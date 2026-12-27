"""Mini API FastAPI de TEST pour valider Prometheus sans attendre l'API de Roudaina.

IMPORTANT : Ce fichier sert uniquement à tester le scraping Prometheus et le module
`src/monitoring/metrics.py` en local. En intégration finale, Roudaina importera
directement `src/monitoring/metrics.py` dans sa vraie API FastAPI.

Lancement :
    uvicorn src.monitoring.mock_api:app --reload --port 8000
"""

import json
import random
import time

from fastapi import FastAPI, Response

from src.monitoring.config import FAULT_CLASSES, REPORTS_DIR
from src.monitoring.metrics import (
    PredictionTimer,
    export_metrics,
    record_api_request,
    record_error,
    record_prediction,
    update_drift_metrics,
    update_model_performance,
)

app = FastAPI(
    title="DefectPredict Monitoring Mock API",
    description="API temporaire de démonstration pour tester /metrics avec Prometheus.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    """Endpoint de vérification de disponibilité (utilisé pour l'alerte API Down)."""
    record_api_request(endpoint="/health", method="GET", status_code=200)
    return {"status": "ok", "service": "defectpredict-monitoring-mock"}


@app.post("/predict")
def mock_predict(payload: dict | None = None) -> dict:
    """Simule une prédiction de défaut et alimente les compteurs/histogrammes Prometheus."""
    try:
        with PredictionTimer() as timer:
            # Simule une latence réaliste (entre 30 ms et 250 ms)
            time.sleep(random.uniform(0.03, 0.25))
            predicted_fault = random.choice(FAULT_CLASSES)

        record_prediction(
            fault_type=predicted_fault,
            latency_seconds=timer.elapsed,
            model_version="mock-v0",
        )
        record_api_request(endpoint="/predict", method="POST", status_code=200)
        return {
            "predicted_fault": predicted_fault,
            "latency_seconds": round(timer.elapsed, 4),
            "note": "Prédiction simulée (mock) pour tester le monitoring.",
        }
    except Exception as exc:  # pragma: no cover
        record_error(error_type=type(exc).__name__)
        record_api_request(endpoint="/predict", method="POST", status_code=500)
        raise


@app.post("/monitoring/sync-drift")
def sync_drift_from_latest_report(report_name: str = "data_drift_report") -> dict:
    """Charge le dernier résumé JSON généré par Evidently AI dans les jauges Prometheus."""
    summary_path = REPORTS_DIR / f"{report_name}_summary.json"
    if not summary_path.exists():
        record_api_request(endpoint="/monitoring/sync-drift", method="POST", status_code=404)
        return {
            "status": "not_found",
            "message": f"Aucun résumé trouvé : {summary_path}. Lance drift_detector.py d'abord.",
        }

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    update_drift_metrics(
        dataset_drift=bool(summary.get("dataset_drift", False)),
        drift_share=float(summary.get("drift_share", 0.0)),
        drifted_columns_count=int(summary.get("drifted_columns_count", 0)),
    )
    record_api_request(endpoint="/monitoring/sync-drift", method="POST", status_code=200)
    return {"status": "synced", "summary": summary}


@app.post("/monitoring/simulate-model-metrics")
def simulate_model_metrics(
    accuracy: float = 0.91,
    macro_recall: float = 0.87,
    macro_f1: float = 0.88,
    model_version: str = "mock-v0",
) -> dict:
    """Permet de tester les alertes Prometheus sur Accuracy / Recall / F1."""
    update_model_performance(
        accuracy=accuracy,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        model_version=model_version,
    )
    record_api_request(endpoint="/monitoring/simulate-model-metrics", method="POST", status_code=200)
    return {
        "status": "updated",
        "accuracy": accuracy,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "model_version": model_version,
    }


@app.get("/metrics")
def metrics() -> Response:
    """Expose toutes les métriques Prometheus au format texte attendu par le scraper."""
    payload, content_type = export_metrics()
    return Response(content=payload, media_type=content_type)
