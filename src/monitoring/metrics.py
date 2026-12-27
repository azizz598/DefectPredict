"""Métriques Prometheus réutilisables pour l'API DefectPredict.

Ce module est conçu pour être importé directement par Roudaina dans son API FastAPI
afin d'exposer automatiquement l'endpoint `/metrics` sans réécrire la logique
d'instrumentation.
"""

import time
from typing import Optional

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# --- 1. Métriques d'inférence / trafic API ---
PREDICTIONS_TOTAL = Counter(
    "defectpredict_predictions_total",
    "Nombre total de prédictions effectuées par classe de défaut.",
    labelnames=["fault_type", "model_version"],
)

API_REQUESTS_TOTAL = Counter(
    "defectpredict_api_requests_total",
    "Nombre total de requêtes HTTP reçues par endpoint et code de statut.",
    labelnames=["endpoint", "method", "status_code"],
)

PREDICTION_ERRORS_TOTAL = Counter(
    "defectpredict_prediction_errors_total",
    "Nombre total d'erreurs survenues lors des prédictions.",
    labelnames=["error_type"],
)

PREDICTION_LATENCY_SECONDS = Histogram(
    "defectpredict_prediction_latency_seconds",
    "Temps de réponse des prédictions en secondes (objectif <= 2.0 s).",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)

# --- 2. Métriques de qualité ML (mises à jour après évaluation batch / MLflow) ---
MODEL_ACCURACY = Gauge(
    "defectpredict_model_accuracy",
    "Accuracy globale courante du modèle en production.",
    labelnames=["model_version"],
)

MODEL_MACRO_RECALL = Gauge(
    "defectpredict_model_macro_recall",
    "Macro Recall courant du modèle sur les 7 classes de défauts.",
    labelnames=["model_version"],
)

MODEL_MACRO_F1 = Gauge(
    "defectpredict_model_macro_f1",
    "Macro F1-score courant du modèle sur les 7 classes de défauts.",
    labelnames=["model_version"],
)

# --- 3. Métriques de Data Drift (mises à jour par drift_detector.py) ---
DATA_DRIFT_DETECTED = Gauge(
    "defectpredict_data_drift_detected",
    "Indicateur binaire de Data Drift global (1 = drift détecté, 0 = stable).",
)

DATA_DRIFT_SHARE = Gauge(
    "defectpredict_data_drift_share",
    "Proportion des features présentant un Data Drift (entre 0 et 1).",
)

DATA_DRIFT_COLUMNS_COUNT = Gauge(
    "defectpredict_data_drift_columns_count",
    "Nombre de features en dérive statistique détectées par Evidently AI.",
)


def record_prediction(
    fault_type: str,
    latency_seconds: float,
    model_version: str = "mock-v0",
) -> None:
    """Enregistre une prédiction réussie et sa latence."""
    PREDICTIONS_TOTAL.labels(
        fault_type=fault_type,
        model_version=model_version,
    ).inc()
    PREDICTION_LATENCY_SECONDS.observe(latency_seconds)


def record_api_request(endpoint: str, method: str, status_code: int) -> None:
    """Enregistre une requête HTTP traitée par l'API."""
    API_REQUESTS_TOTAL.labels(
        endpoint=endpoint,
        method=method.upper(),
        status_code=str(status_code),
    ).inc()


def record_error(error_type: str = "inference_error") -> None:
    """Enregistre une erreur de prédiction."""
    PREDICTION_ERRORS_TOTAL.labels(error_type=error_type).inc()


def update_model_performance(
    accuracy: float,
    macro_recall: float,
    macro_f1: float,
    model_version: str = "v1",
) -> None:
    """Met à jour les jauges de performance ML (ex. depuis MLflow ou évaluation)."""
    MODEL_ACCURACY.labels(model_version=model_version).set(accuracy)
    MODEL_MACRO_RECALL.labels(model_version=model_version).set(macro_recall)
    MODEL_MACRO_F1.labels(model_version=model_version).set(macro_f1)


def update_drift_metrics(
    dataset_drift: bool,
    drift_share: float,
    drifted_columns_count: int,
) -> None:
    """Met à jour les jauges de Data Drift issues du rapport Evidently AI."""
    DATA_DRIFT_DETECTED.set(1.0 if dataset_drift else 0.0)
    DATA_DRIFT_SHARE.set(float(drift_share))
    DATA_DRIFT_COLUMNS_COUNT.set(float(drifted_columns_count))


def export_metrics() -> tuple[bytes, str]:
    """Retourne le payload Prometheus et le Content-Type pour FastAPI."""
    return generate_latest(), CONTENT_TYPE_LATEST


class PredictionTimer:
    """Context manager pratique pour mesurer automatiquement la latence."""

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self) -> "PredictionTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._start is not None:
            self.elapsed = time.perf_counter() - self._start
