from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import FEATURES

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_variable_manquante():
    assert client.post("/predict", json={}).status_code == 422


def test_predict_mauvais_type():
    data = {name: 1.0 for name in FEATURES}
    data["X_Minimum"] = "abc"
    assert client.post("/predict", json=data).status_code == 422


def test_predict_sans_modele():
    data = {name: 1.0 for name in FEATURES}
    assert client.post("/predict", json=data).status_code == 503


def test_variables_identiques_aux_donnees():
    with open("data/processed/X_train.csv", encoding="utf-8") as f:
        columns = f.readline().strip().split(",")
    assert columns == FEATURES
    

def test_metrics():
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "defectpredict_api_requests_total" in response.text