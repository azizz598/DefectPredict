"""Chargement en lecture seule du dataset brut Steel Plates Faults.

Format réel (vérifié) :
- data/raw/Faults.NNA      : valeurs séparées par tabulation, SANS en-tête, fins de ligne CRLF
- data/raw/Faults27x7_var  : un nom de colonne par ligne (34 noms : 27 variables + 7 classes)

Ce module ne modifie jamais les fichiers bruts : il renvoie une copie en mémoire.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DATA_FILE = RAW_DIR / "Faults.NNA"
NAMES_FILE = RAW_DIR / "Faults27x7_var"

# Les 7 colonnes de classes, dans l'ordre du fichier original
# (orthographe d'origine conservée : "K_Scatch" et non "K_Scratch").
CLASS_COLUMNS = ["Pastry", "Z_Scratch", "K_Scatch", "Stains",
                 "Dirtiness", "Bumps", "Other_Faults"]


def read_column_names(path: Path = NAMES_FILE) -> list[str]:
    names = [line.strip() for line in path.read_text(encoding="ascii").splitlines()]
    return [n for n in names if n]


def load_raw() -> pd.DataFrame:
    names = read_column_names()
    df = pd.read_csv(DATA_FILE, sep="\t", header=None, names=names)
    if df.shape[1] != len(names):
        raise ValueError(f"{df.shape[1]} colonnes lues, {len(names)} noms attendus")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in CLASS_COLUMNS]
