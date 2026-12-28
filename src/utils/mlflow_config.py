"""
Configuration portable de MLflow (local SQLite par defaut, pret pour DagsHub via .env).

Responsable : Hadil Mansour
"""

import hashlib
import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
MLRUNS_DIR = ROOT / "mlruns"
DEFAULT_DB = MLRUNS_DIR / "mlflow.db"
DEFAULT_EXPERIMENT = "DefectPredict"


def get_dataset_version_hash() -> str:
    """
    Recupere une empreinte reproductible de la version des donnees (dvc.lock ou X_train.csv).
    """
    dvc_lock = ROOT / "dvc.lock"
    if dvc_lock.exists():
        content = dvc_lock.read_bytes()
        return "dvc:" + hashlib.sha256(content).hexdigest()[:12]

    x_train = ROOT / "data" / "processed" / "X_train.csv"
    if x_train.exists():
        content = x_train.read_bytes()
        return "csv:" + hashlib.sha256(content).hexdigest()[:12]
    return "unknown"


def configure_mlflow(experiment_name: str | None = None) -> tuple[str, str]:
    """
    Configure le Tracking URI et l'experience MLflow.
    - Charge .env si present (sans jamais exposer de secret dans le code).
    - Utilise sqlite:///.../mlruns/mlflow.db si MLFLOW_TRACKING_URI est vide.
    Retourne (tracking_uri, experiment_name).
    """
    load_dotenv(ROOT / ".env")

    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        tracking_uri = env_uri
    else:
        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{DEFAULT_DB.resolve().as_posix()}"

    exp_name = (experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT).strip()

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_name)
    return tracking_uri, exp_name


def get_ui_command(tracking_uri: str, port: int = 5000) -> str:
    """Retourne la commande PowerShell pour ouvrir l'interface web MLflow."""
    if tracking_uri.startswith("sqlite:///"):
        return f"mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port {port}"
    return f"Ouvrir directement : {tracking_uri}"