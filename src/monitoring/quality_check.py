"""Contrôle qualité / schéma des données entrantes (réutilise `src/data/schema.py` d'Aziz).

Permet de distinguer :
- un **Data Drift** statistique (détecté par Evidently AI),
- d'une **violation de contrat physique** (ex. capteur défaillant, Luminosity_Index > 1,
  TypeOfSteel A300 + A400 != 1, X_Minimum > X_Maximum, valeur manquante).
"""

import pandas as pd

from src.monitoring.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    INTEGER_FEATURES,
    PHYSICAL_RANGES,
)


def check_incoming_data_quality(df: pd.DataFrame) -> dict:
    """Exécute les 47 règles physiques du contrat d'Aziz + contrôle des NaN."""
    missing_values = int(df[[c for c in FEATURE_COLUMNS if c in df.columns]].isna().sum().sum())

    # Réutilise directement la fonction officielle d'Aziz si le fichier est présent
    try:
        from src.data.schema import check_rules  # type: ignore

        raw_violations = check_rules(df)
        used_official_schema = True
    except ImportError:
        raw_violations = _fallback_check_rules(df)
        used_official_schema = False

    active_violations = {rule: int(count) for rule, count in raw_violations.items() if count > 0}
    total_violations = sum(active_violations.values())

    return {
        "rows_checked": len(df),
        "total_rules": len(raw_violations),
        "missing_values": missing_values,
        "violated_rules_count": len(active_violations),
        "total_violations": total_violations,
        "violations_detail": active_violations,
        "status": "OK" if (total_violations == 0 and missing_values == 0) else "VIOLATION",
        "used_official_schema": used_official_schema,
    }


def _fallback_check_rules(X: pd.DataFrame) -> dict[str, int]:
    """Implémentation de secours identique aux 47 règles de `src/data/schema.py`."""
    v: dict[str, int] = {}
    missing_cols = [c for c in FEATURE_COLUMNS if c not in X.columns]
    if missing_cols:
        return {f"missing_column:{c}": len(X) for c in missing_cols}

    for col, (lo, hi) in PHYSICAL_RANGES.items():
        s = X[col]
        bad = ((s < lo) if lo is not None else False) | ((s > hi) if hi is not None else False)
        v[f"range:{col}"] = int(pd.Series(bad, index=X.index).sum())
    for col in INTEGER_FEATURES:
        s = X[col].dropna()
        v[f"integer:{col}"] = int((s % 1 != 0).sum())
    for col in CATEGORICAL_FEATURES:
        v[f"binary:{col}"] = int((~X[col].dropna().isin([0, 1])).sum())

    both = X[CATEGORICAL_FEATURES].dropna()
    v["steel_type_exactly_one"] = int((both.sum(axis=1) != 1).sum())
    v["X_Minimum<=X_Maximum"] = int((X["X_Minimum"] > X["X_Maximum"]).sum())
    v["Y_Minimum<=Y_Maximum"] = int((X["Y_Minimum"] > X["Y_Maximum"]).sum())
    v["Min_Lum<=Max_Lum"] = int((X["Minimum_of_Luminosity"] > X["Maximum_of_Luminosity"]).sum())
    return v
