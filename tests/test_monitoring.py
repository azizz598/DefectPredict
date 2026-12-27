"""Tests unitaires autonomes pour la partie Monitoring (Sandra Aifa).

Vérifie l'alignement exact avec `docs/data_contract.md` v1.0.1 d'Aziz Jlassi :
ordre des 27 colonnes, 7 classes (`K_Scatch` sans « r »), 47 règles physiques,
détection de drift, alertes et export Prometheus.
"""

from src.monitoring.alert_checker import evaluate_monitoring_state
from src.monitoring.config import (
    CATEGORICAL_FEATURES,
    FAULT_CLASSES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.monitoring.drift_detector import classify_drift_severity
from src.monitoring.metrics import (
    export_metrics,
    record_api_request,
    record_prediction,
    update_drift_metrics,
    update_model_performance,
)
from src.monitoring.quality_check import check_incoming_data_quality
from src.monitoring.simulate_drift import (
    apply_simulated_drift,
    generate_synthetic_dataset,
)


def test_dataset_schema_matches_aziz_contract() -> None:
    assert len(NUMERIC_FEATURES) == 25
    assert len(CATEGORICAL_FEATURES) == 2
    assert len(FEATURE_COLUMNS) == 27
    # Vérifie l'ordre exact fixé par Aziz dans docs/data_contract.md (lignes 12 & 13)
    assert FEATURE_COLUMNS[11] == "TypeOfSteel_A300"
    assert FEATURE_COLUMNS[12] == "TypeOfSteel_A400"
    assert FEATURE_COLUMNS[0] == "X_Minimum"
    assert FEATURE_COLUMNS[-1] == "SigmoidOfAreas"
    assert len(FAULT_CLASSES) == 7
    assert "K_Scatch" in FAULT_CLASSES
    assert TARGET_COLUMN == "Fault_Type"


def test_synthetic_dataset_and_drift_simulation_respect_physical_rules() -> None:
    df = generate_synthetic_dataset(n_samples=200, seed=42)
    assert list(df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert len(df) == 200
    assert check_incoming_data_quality(df)["status"] == "OK"

    drifted = apply_simulated_drift(df, seed=42)
    assert drifted.shape == df.shape
    assert drifted["Steel_Plate_Thickness"].mean() > df["Steel_Plate_Thickness"].mean() + 30
    # Le drift simulé ne doit pas violer les règles physiques du contrat
    assert check_incoming_data_quality(drifted)["status"] == "OK"


def test_quality_check_catches_physical_violation() -> None:
    df = generate_synthetic_dataset(n_samples=20, seed=7)
    df.loc[0, "Luminosity_Index"] = 5.0  # hors [-1, 1]
    df.loc[1, "TypeOfSteel_A400"] = df.loc[1, "TypeOfSteel_A300"]  # somme != 1

    report = check_incoming_data_quality(df)
    assert report["status"] == "VIOLATION"
    assert "range:Luminosity_Index" in report["violations_detail"]
    assert "steel_type_exactly_one" in report["violations_detail"]


def test_drift_severity_thresholds() -> None:
    assert classify_drift_severity(0.10) == "OK"
    assert classify_drift_severity(0.25) == "WARNING"
    assert classify_drift_severity(0.50) == "CRITICAL"


def test_prometheus_metrics_export() -> None:
    record_prediction(fault_type="Z_Scratch", latency_seconds=0.12, model_version="test-v0")
    record_api_request(endpoint="/predict", method="POST", status_code=200)
    update_model_performance(accuracy=0.91, macro_recall=0.87, macro_f1=0.88, model_version="test-v0")
    update_drift_metrics(dataset_drift=True, drift_share=0.33, drifted_columns_count=9)

    payload, content_type = export_metrics()
    text = payload.decode("utf-8")

    assert "text/plain" in content_type
    assert "defectpredict_predictions_total" in text
    assert "defectpredict_prediction_latency_seconds" in text
    assert "defectpredict_model_macro_recall" in text
    assert "defectpredict_data_drift_share" in text


def test_alert_checker_ok_state() -> None:
    result = evaluate_monitoring_state(
        drift_summary={"drift_share": 0.05, "drifted_columns_count": 1, "total_columns": 27},
        accuracy=0.93,
        macro_recall=0.90,
        macro_f1=0.91,
        latency_p95_seconds=0.20,
        error_rate=0.005,
        availability=0.999,
    )
    assert result["overall_status"] == "OK"
    assert result["retraining_required"] is False
    assert result["alerts_count"] == 0


def test_alert_checker_warning_state() -> None:
    result = evaluate_monitoring_state(
        drift_summary={"drift_share": 0.30, "drifted_columns_count": 8, "total_columns": 27},
        accuracy=0.88,
        macro_recall=0.83,
        macro_f1=0.84,
        latency_p95_seconds=2.5,
    )
    assert result["overall_status"] == "WARNING"
    assert result["retraining_required"] is False
    assert result["alerts_count"] == 4


def test_alert_checker_critical_triggers_retraining() -> None:
    result = evaluate_monitoring_state(
        drift_summary={"drift_share": 0.55, "drifted_columns_count": 15, "total_columns": 27},
        accuracy=0.82,
        macro_recall=0.75,
        macro_f1=0.77,
    )
    assert result["overall_status"] == "CRITICAL"
    assert result["retraining_required"] is True
    assert "réentraînement" in result["recommended_action"].lower()
