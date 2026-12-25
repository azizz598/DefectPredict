"""
Chargement du dataset officiel (split Aziz), encodage fixe des classes,
reutilisation du preprocesseur sans Data Leakage et CV stratifiee.
Projet : DefectPredict
Responsable : Hadil Mansour
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold

from src.data.preprocessing import build_preprocessor, build_preprocessor_from_params
from src.data.schema import BINARY_FEATURES, CONTINUOUS_FEATURES

ROOT = Path(__file__).resolve().parents[2]
PARAMS_FILE = ROOT / "params.yaml"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_params(params_file: Path = PARAMS_FILE) -> dict[str, Any]:
    with open(params_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(
    processed_dir: Path = PROCESSED_DIR,
    params_file: Path = PARAMS_FILE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Charge X_train, X_test, y_train, y_test et l'ordre officiel des classes."""
    params = load_params(params_file)
    target_col = params["target"]["name"]
    class_order = list(params["target"]["class_columns"])

    X_train = pd.read_csv(processed_dir / "X_train.csv")
    X_test = pd.read_csv(processed_dir / "X_test.csv")
    y_train = pd.read_csv(processed_dir / "y_train.csv")[target_col]
    y_test = pd.read_csv(processed_dir / "y_test.csv")[target_col]

    # Verification stricte de l'alignement et des classes autorisees
    assert list(X_train.columns) == list(X_test.columns), "Colonnes Train/Test non alignees."
    unknown_train = set(y_train.unique()) - set(class_order)
    unknown_test = set(y_test.unique()) - set(class_order)
    assert not unknown_train and not unknown_test, f"Classes inconnues: {unknown_train | unknown_test}"

    return X_train, X_test, y_train, y_test, class_order


def encode_labels(y: pd.Series | np.ndarray, class_order: list[str]) -> np.ndarray:
    """Convertit les noms de classes en entiers 0..K-1 selon class_order."""
    mapping = {label: idx for idx, label in enumerate(class_order)}
    return np.array([mapping[str(val)] for val in y], dtype=int)


def decode_labels(y_idx: np.ndarray | list[int], class_order: list[str]) -> np.ndarray:
    """Convertit les entiers 0..K-1 en noms de classes officiels."""
    return np.array([class_order[int(idx)] for idx in y_idx], dtype=object)


def get_preprocessor(
    scale: bool = True,
    features: list[str] | None = None,
    params_file: Path = PARAMS_FILE,
) -> ColumnTransformer:
    """
    Retourne un ColumnTransformer NON ajuste reutilisant la recette d'Aziz.
    A utiliser uniquement a l'interieur d'un sklearn Pipeline (.fit sur X_train seul).
    """
    if scale:
        return build_preprocessor_from_params(features=features, params_file=params_file)

    params = load_params(params_file)
    pp = params["preprocessing"]
    dropped = params["cleaning"]["drop_features"]
    feats = features or [f for f in CONTINUOUS_FEATURES + BINARY_FEATURES if f not in dropped]
    return build_preprocessor(
        features=feats,
        log_features=pp["log_features"],
        impute_strategy=pp["impute_strategy"],
        scale=False,
    )


def get_cv_splitter(n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    """StratifiedKFold fixe pour comparer tous les modeles sur les memes folds."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)