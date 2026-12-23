"""Stage 2 – Data Preparation.

1. Création de la cible Fault_Type (étape 3, src/data/target.py)
2. Nettoyage (étape 4, src/data/clean.py) : types, valeurs manquantes, doublons,
   règles physiques, mesure des outliers, retrait éventuel de variables

Aucune statistique n'est apprise ici (pas de scaling / imputation) -> pas de fuite avant le split.

Entrée  : data/raw/ + params.yaml (sections target, cleaning)
Sorties : data/processed/dataset.csv
          reports/target_report.json
          reports/preparation_report.json

Usage :
    python src/data/prepare.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import clean  # noqa: E402
from src.data.load_raw import ROOT, load_raw  # noqa: E402
from src.data.schema import FEATURES  # noqa: E402
from src.data.target import build_fault_type  # noqa: E402

PARAMS_FILE = ROOT / "params.yaml"
OUT_FILE = ROOT / "data" / "processed" / "dataset.csv"
TARGET_REPORT = ROOT / "reports" / "target_report.json"
PREP_REPORT = ROOT / "reports" / "preparation_report.json"


def load_params() -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))


def roundtrip_check(raw: pd.DataFrame, prepared: pd.DataFrame, class_columns: list[str],
                    target: str) -> int:
    """Reconstruit les colonnes 0/1 à partir de Fault_Type et compare à l'original (doit valoir 0)."""
    rebuilt = pd.get_dummies(prepared[target]).reindex(columns=class_columns).astype(int)
    original = raw.loc[prepared.index, class_columns].astype(int)
    return int((rebuilt.values != original.values).any(axis=1).sum())


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    # newline="\n" : fichiers identiques octet par octet sous Windows et Linux (hash DVC stables)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    params = load_params()
    p, c = params["target"], params["cleaning"]
    class_cols, target = p["class_columns"], p["name"]

    raw = load_raw()
    if [col for col in raw.columns if col not in class_cols] != FEATURES:
        raise RuntimeError("Les variables du fichier brut ne correspondent pas au schéma (src/data/schema.py)")

    # --- 1. Cible -------------------------------------------------------------
    df, t_rep = build_fault_type(raw, class_cols, target, p["ambiguous_policy"])
    mismatches = roundtrip_check(raw, df, class_cols, target)
    if mismatches:
        raise RuntimeError(f"{mismatches} ligne(s) : Fault_Type ne correspond pas aux colonnes d'origine")
    write_json(TARGET_REPORT, t_rep.to_dict() | {
        "target_name": target, "ambiguous_policy": p["ambiguous_policy"], "class_order": class_cols,
        "class_pct": {k: round(100 * v / t_rep.n_rows_out, 2) for k, v in t_rep.class_counts.items()},
        "roundtrip_mismatches": mismatches,
    })

    # --- 2. Nettoyage ---------------------------------------------------------
    steps = {}
    n0 = len(df)
    df, steps["types"] = clean.enforce_types(df, target)
    df, steps["missing"] = clean.handle_missing(df, target, c["missing_features"])
    df, steps["duplicates"] = clean.handle_duplicates(df, target, c["duplicates"], c["conflicting_duplicates"])
    df, steps["rule_violations"] = clean.handle_rule_violations(df, c["rule_violations"])
    if c["outliers"] != "keep":
        raise ValueError("Seule la politique 'keep' est autorisée pour les outliers (voir docs/data_pipeline.md)")
    steps["outliers"] = clean.outlier_summary(df, FEATURES)
    df, steps["drop_features"] = clean.drop_features(df, c["drop_features"])

    features_out = [f for f in FEATURES if f not in c["drop_features"]]
    assert list(df.columns) == features_out + [target], "Ordre des colonnes modifié"
    assert not set(class_cols) & set(df.columns), "Fuite : une colonne de classe est restée"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False, lineterminator="\n")

    write_json(PREP_REPORT, {
        "params": c,
        "rows": {"after_target": n0, "final": len(df), "removed": n0 - len(df)},
        "steps": steps,
        "output": {"file": OUT_FILE.relative_to(ROOT).as_posix(), "shape": list(df.shape),
                   "features": features_out, "target": target,
                   "dtypes": {col: str(t) for col, t in df.dtypes.items()},
                   "class_counts": {k: int(v) for k, v in df[target].value_counts()
                                    .reindex(class_cols).items()}},
        "distribution": clean.distribution_snapshot(df, features_out),
    })

    print(f"Cible        : {t_rep.n_rows_in} -> {t_rep.n_rows_out} lignes, aller-retour {mismatches} écart")
    print(f"Manquantes   : {steps['missing']['total']}")
    print(f"Doublons     : exacts {steps['duplicates']['exact_duplicates']}, conflictuels {steps['duplicates']['conflicting_groups']}")
    print(f"Règles       : {steps['rule_violations']['n_rules']} vérifiées, violations {steps['rule_violations']['violations'] or 0}")
    print(f"Outliers     : {steps['outliers']['rows_with_any_outlier']} lignes concernées (conservées)")
    print(f"Types modifiés : {steps['types']['changed'] or 'aucun'}")
    print(f"Sortie       : {OUT_FILE.relative_to(ROOT)} {df.shape}, {n0 - len(df)} ligne(s) retirée(s)")


if __name__ == "__main__":
    main()
