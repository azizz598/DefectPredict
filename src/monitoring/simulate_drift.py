"""Préparation des données de référence & simulation de Data Drift (Sandra Aifa).

Alignée sur le pipeline d'Aziz Jlassi (`docs/data_contract.md` v1.0.1) :
- Si `data/processed/X_train.csv` et `X_test.csv` existent (après `dvc repro`),
  les utilise directement (`X_train` = référence 1 552 lignes, `X_test` = lot stable 389 lignes).
- Sinon (ex. exécution isolée dans Google Colab), télécharge le fichier UCI `Faults.NNA`
  et reproduit exactement le split **80/20 stratifié `random_state=42`** défini dans `params.yaml`.
- La simulation de drift respecte les **bornes physiques** de `src/data/schema.py` et maintient
  la cohérence des variables dérivées (`LogOfAreas`, `TypeOfSteel_A400 = 1 - TypeOfSteel_A300`).

Usage :
    python -m src.monitoring.simulate_drift
    python -m src.monitoring.simulate_drift --synthetic
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from src.monitoring.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_CURRENT_CLEAN_CSV,
    DEFAULT_CURRENT_DRIFT_CSV,
    DEFAULT_REFERENCE_CSV,
    FAULT_CLASSES,
    FEATURE_COLUMNS,
    INTEGER_FEATURES,
    NUMERIC_FEATURES,
    PHYSICAL_RANGES,
    SPLIT_RANDOM_STATE,
    SPLIT_TEST_SIZE,
    TARGET_COLUMN,
    UCI_DATASET_URL,
    X_TEST_CSV,
    X_TRAIN_CSV,
    Y_TEST_CSV,
    Y_TRAIN_CSV,
)


def download_uci_dataset(raw_path: Path) -> Path:
    """Télécharge le fichier brut Faults.NNA depuis UCI si absent."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        print(f"[INFO] Fichier brut déjà présent : {raw_path}")
        return raw_path

    print(f"[INFO] Téléchargement du dataset UCI depuis {UCI_DATASET_URL} ...")
    response = requests.get(UCI_DATASET_URL, timeout=60)
    response.raise_for_status()
    raw_path.write_bytes(response.content)
    print(f"[OK] Dataset sauvegardé dans : {raw_path}")
    return raw_path


def load_uci_dataframe(raw_path: Path) -> pd.DataFrame:
    """Charge Faults.NNA et construit la colonne cible `Fault_Type` (ordre exact du contrat)."""
    all_columns = FEATURE_COLUMNS + FAULT_CLASSES
    df = pd.read_csv(raw_path, sep=r"\s+", header=None, names=all_columns)
    df[TARGET_COLUMN] = df[FAULT_CLASSES].idxmax(axis=1)
    df = df.drop(columns=FAULT_CLASSES)
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


def load_from_dvc_outputs() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Charge les vrais fichiers d'Aziz (`X_train/y_train` et `X_test/y_test`) si présents."""
    if not (X_TRAIN_CSV.exists() and X_TEST_CSV.exists() and Y_TRAIN_CSV.exists() and Y_TEST_CSV.exists()):
        return None

    ref_df = pd.read_csv(X_TRAIN_CSV)
    ref_df[TARGET_COLUMN] = pd.read_csv(Y_TRAIN_CSV)[TARGET_COLUMN]

    cur_clean_df = pd.read_csv(X_TEST_CSV)
    cur_clean_df[TARGET_COLUMN] = pd.read_csv(Y_TEST_CSV)[TARGET_COLUMN]
    print(f"[OK] Fichiers officiels DVC d'Aziz chargés : X_train={len(ref_df)}, X_test={len(cur_clean_df)}")
    return ref_df, cur_clean_df


def generate_synthetic_dataset(n_samples: int = 1941, seed: int = SPLIT_RANDOM_STATE) -> pd.DataFrame:
    """Génère un jeu synthétique respectant les 47 règles physiques de `schema.py`."""
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {}

    x_min = rng.integers(0, 1400, size=n_samples)
    width = rng.integers(2, 250, size=n_samples)
    y_min = rng.integers(7000, 12000000, size=n_samples)
    height = rng.integers(2, 300, size=n_samples)

    data["X_Minimum"] = x_min
    data["X_Maximum"] = x_min + width
    data["Y_Minimum"] = y_min
    data["Y_Maximum"] = y_min + height
    areas = np.maximum(1, rng.lognormal(mean=5.8, sigma=1.1, size=n_samples).astype(int))
    data["Pixels_Areas"] = areas
    data["X_Perimeter"] = np.maximum(1, rng.gamma(shape=3.0, scale=20.0, size=n_samples).astype(int))
    data["Y_Perimeter"] = np.maximum(1, rng.gamma(shape=3.0, scale=20.0, size=n_samples).astype(int))
    min_lum = rng.integers(20, 140, size=n_samples)
    max_lum = np.minimum(255, min_lum + rng.integers(5, 100, size=n_samples))
    avg_lum = (min_lum + max_lum) / 2.0
    data["Sum_of_Luminosity"] = np.maximum(0, (areas * avg_lum).astype(int))
    data["Minimum_of_Luminosity"] = min_lum
    data["Maximum_of_Luminosity"] = max_lum
    data["Length_of_Conveyer"] = np.maximum(data["X_Maximum"] + 10, rng.integers(1227, 1795, size=n_samples))
    steel_a300 = rng.integers(0, 2, size=n_samples)
    data["TypeOfSteel_A300"] = steel_a300
    data["TypeOfSteel_A400"] = 1 - steel_a300
    data["Steel_Plate_Thickness"] = np.clip(rng.normal(loc=80, scale=25, size=n_samples).astype(int), 40, 300)

    for col in ["Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index",
                "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index", "SigmoidOfAreas"]:
        data[col] = np.clip(rng.uniform(0.05, 0.95, size=n_samples), 0.0, 1.0)

    data["LogOfAreas"] = np.log10(areas)
    data["Log_X_Index"] = np.log10(width)
    data["Log_Y_Index"] = np.log10(height)
    data["Orientation_Index"] = np.clip(rng.normal(0.0, 0.4, size=n_samples), -1.0, 1.0)
    data["Luminosity_Index"] = np.clip((avg_lum / 128.0) - 1.0, -1.0, 1.0)

    # Proportions réalistes des 7 défauts (rapport ~12 entre Other_Faults et Dirtiness)
    probs = [0.0814, 0.0979, 0.2014, 0.0371, 0.0283, 0.2071, 0.3468]
    probs = np.array(probs) / np.sum(probs)
    data[TARGET_COLUMN] = rng.choice(FAULT_CLASSES, size=n_samples, p=probs)

    return pd.DataFrame(data)[FEATURE_COLUMNS + [TARGET_COLUMN]]


def apply_simulated_drift(df: pd.DataFrame, seed: int = SPLIT_RANDOM_STATE) -> pd.DataFrame:
    """Introduit un Data Drift industriel réaliste tout en respectant les règles physiques.

    Maintient notamment `LogOfAreas = log10(Pixels_Areas)`, `TypeOfSteel_A400 = 1 - A300`
    et les bornes de `src/data/schema.py` pour ne simuler que du *Data Drift* (et non
    des erreurs de formatage / capteurs cassés).
    """
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    # Dérive de taille des défauts (se propage naturellement à LogOfAreas comme en réel)
    if "Pixels_Areas" in drifted.columns:
        new_areas = np.maximum(1, np.round(drifted["Pixels_Areas"] * 2.1)).astype(int)
        drifted["Pixels_Areas"] = new_areas
        if "LogOfAreas" in drifted.columns:
            drifted["LogOfAreas"] = np.log10(new_areas).round(4)

    if "X_Perimeter" in drifted.columns:
        drifted["X_Perimeter"] = np.maximum(1, np.round(drifted["X_Perimeter"] * 1.65)).astype(int)
    if "Y_Perimeter" in drifted.columns:
        drifted["Y_Perimeter"] = np.maximum(1, np.round(drifted["Y_Perimeter"] * 1.55)).astype(int)

    # Dérive de luminosité & épaisseur (bornées selon schema.py)
    if "Luminosity_Index" in drifted.columns:
        drifted["Luminosity_Index"] = np.clip(drifted["Luminosity_Index"] + 0.38, -1.0, 1.0)
    if "Steel_Plate_Thickness" in drifted.columns:
        drifted["Steel_Plate_Thickness"] = np.maximum(
            1, np.round(drifted["Steel_Plate_Thickness"] + 45)
        ).astype(int)
    if "Orientation_Index" in drifted.columns:
        drifted["Orientation_Index"] = np.clip(drifted["Orientation_Index"] * -0.9 + 0.25, -1.0, 1.0)
    if "Edges_Index" in drifted.columns:
        drifted["Edges_Index"] = np.clip(drifted["Edges_Index"] * 0.55, 0.0, 1.0)

    # Changement de mix production entre acier A300 et A400 (règle A300 + A400 = 1 préservée)
    if "TypeOfSteel_A300" in drifted.columns and "TypeOfSteel_A400" in drifted.columns:
        flip_mask = rng.random(len(drifted)) < 0.40
        drifted.loc[flip_mask, "TypeOfSteel_A300"] = 1 - drifted.loc[flip_mask, "TypeOfSteel_A300"]
        drifted["TypeOfSteel_A400"] = 1 - drifted["TypeOfSteel_A300"]

    # Recale strictement dans les bornes physiques et types entiers
    for col in FEATURE_COLUMNS:
        if col in drifted.columns and col in PHYSICAL_RANGES:
            lo, hi = PHYSICAL_RANGES[col]
            if lo is not None:
                drifted[col] = drifted[col].clip(lower=lo)
            if hi is not None:
                drifted[col] = drifted[col].clip(upper=hi)
        if col in INTEGER_FEATURES and col in drifted.columns:
            drifted[col] = np.round(drifted[col]).astype(int)

    return drifted


def prepare_monitoring_datasets(use_synthetic: bool = False, seed: int = SPLIT_RANDOM_STATE) -> dict[str, Path]:
    """Prépare référence (`X_train`), courant stable (`X_test`) et courant drifté."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    source_label = "synthétique"
    dvc_pair = None if use_synthetic else load_from_dvc_outputs()

    if dvc_pair is not None:
        reference_df, current_clean_df = dvc_pair
        source_label = "DVC d'Aziz (X_train.csv / X_test.csv)"
    else:
        if use_synthetic:
            print("[INFO] Génération de données synthétiques (mode hors-ligne)...")
            df = generate_synthetic_dataset(n_samples=1941, seed=seed)
        else:
            raw_path = DATA_RAW_DIR / "Faults.NNA"
            download_uci_dataset(raw_path)
            df = load_uci_dataframe(raw_path)
            source_label = "UCI Faults.NNA (split 80/20 stratifié identique à params.yaml)"

        # Split 80/20 stratifié random_state=42 identique à src/data/split.py d'Aziz
        reference_df, current_clean_df = train_test_split(
            df,
            test_size=SPLIT_TEST_SIZE,
            random_state=seed,
            stratify=df[TARGET_COLUMN],
        )
        reference_df = reference_df.reset_index(drop=True)
        current_clean_df = current_clean_df.reset_index(drop=True)

    current_drifted_df = apply_simulated_drift(current_clean_df, seed=seed)

    reference_df.to_csv(DEFAULT_REFERENCE_CSV, index=False)
    current_clean_df.to_csv(DEFAULT_CURRENT_CLEAN_CSV, index=False)
    current_drifted_df.to_csv(DEFAULT_CURRENT_DRIFT_CSV, index=False)

    print(f"[INFO] Source : {source_label}")
    print(f"[OK] Référence (X_train)      : {DEFAULT_REFERENCE_CSV} ({len(reference_df)} lignes)")
    print(f"[OK] Courant stable (X_test)  : {DEFAULT_CURRENT_CLEAN_CSV} ({len(current_clean_df)} lignes)")
    print(f"[OK] Courant drifté (simulé)  : {DEFAULT_CURRENT_DRIFT_CSV} ({len(current_drifted_df)} lignes)")

    return {
        "reference": DEFAULT_REFERENCE_CSV,
        "current_clean": DEFAULT_CURRENT_CLEAN_CSV,
        "current_drifted": DEFAULT_CURRENT_DRIFT_CSV,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prépare les jeux de référence (X_train/X_test) et simule un Data Drift."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Utiliser des données synthétiques au lieu d'UCI ou des sorties DVC.",
    )
    args = parser.parse_args()
    prepare_monitoring_datasets(use_synthetic=args.synthetic)


if __name__ == "__main__":
    main()
