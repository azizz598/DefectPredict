"""Schéma attendu des 27 variables explicatives et règles de validité.

Les règles viennent de la DÉFINITION des variables (géométrie, niveaux de gris 8 bits,
indices normalisés), pas seulement des min/max observés. Elles ont été vérifiées sur les
données réelles le 2026-12-20 : 0 violation.

Ce module sera réutilisé par le Stage 1 (validation) à l'étape 6.
"""
import pandas as pd

FEATURES = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas", "X_Perimeter",
    "Y_Perimeter", "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity",
    "Length_of_Conveyer", "TypeOfSteel_A300", "TypeOfSteel_A400", "Steel_Plate_Thickness",
    "Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index", "Edges_X_Index",
    "Edges_Y_Index", "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
]
INTEGER_FEATURES = FEATURES[:14]
FLOAT_FEATURES = FEATURES[14:]
BINARY_FEATURES = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
CONTINUOUS_FEATURES = [f for f in FEATURES if f not in BINARY_FEATURES]

# Bornes inclusives (None = pas de borne)
RANGES: dict[str, tuple[float | None, float | None]] = {
    "X_Minimum": (0, None), "X_Maximum": (0, None),
    "Y_Minimum": (0, None), "Y_Maximum": (0, None),
    "Pixels_Areas": (1, None), "X_Perimeter": (1, None), "Y_Perimeter": (1, None),
    "Sum_of_Luminosity": (0, None),
    "Minimum_of_Luminosity": (0, 255), "Maximum_of_Luminosity": (0, 255),  # niveaux de gris 8 bits
    "Length_of_Conveyer": (1, None), "Steel_Plate_Thickness": (1, None),
    "TypeOfSteel_A300": (0, 1), "TypeOfSteel_A400": (0, 1),
    **{f: (0, 1) for f in ["Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index",
                           "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index", "SigmoidOfAreas"]},
    "LogOfAreas": (0, None), "Log_X_Index": (0, None), "Log_Y_Index": (0, None),
    "Orientation_Index": (-1, 1), "Luminosity_Index": (-1, 1),
}


def check_rules(X: pd.DataFrame) -> dict[str, int]:
    """Renvoie {nom_de_règle: nb de lignes en violation}. Les NaN ne sont pas comptés ici."""
    v: dict[str, int] = {}
    missing_cols = [c for c in FEATURES if c not in X.columns]
    if missing_cols:
        return {f"missing_column:{c}": len(X) for c in missing_cols}

    for col, (lo, hi) in RANGES.items():
        s = X[col]
        bad = ((s < lo) if lo is not None else False) | ((s > hi) if hi is not None else False)
        v[f"range:{col}"] = int(pd.Series(bad, index=X.index).sum())
    for col in INTEGER_FEATURES:
        s = X[col].dropna()
        v[f"integer:{col}"] = int((s % 1 != 0).sum())
    for col in BINARY_FEATURES:
        v[f"binary:{col}"] = int((~X[col].dropna().isin([0, 1])).sum())

    both = X[BINARY_FEATURES].dropna()
    v["steel_type_exactly_one"] = int((both.sum(axis=1) != 1).sum())
    v["X_Minimum<=X_Maximum"] = int((X["X_Minimum"] > X["X_Maximum"]).sum())
    v["Y_Minimum<=Y_Maximum"] = int((X["Y_Minimum"] > X["Y_Maximum"]).sum())
    v["Min_Lum<=Max_Lum"] = int((X["Minimum_of_Luminosity"] > X["Maximum_of_Luminosity"]).sum())
    return v


def violation_mask(X: pd.DataFrame) -> pd.Series:
    """True pour chaque ligne qui viole au moins une règle (utilisé par la politique 'drop')."""
    m = pd.Series(False, index=X.index)
    for col, (lo, hi) in RANGES.items():
        if lo is not None:
            m |= X[col] < lo
        if hi is not None:
            m |= X[col] > hi
    for col in INTEGER_FEATURES:
        m |= X[col].notna() & (X[col] % 1 != 0)
    m |= X[BINARY_FEATURES].notna().all(axis=1) & (X[BINARY_FEATURES].sum(axis=1) != 1)
    m |= X["X_Minimum"] > X["X_Maximum"]
    m |= X["Y_Minimum"] > X["Y_Maximum"]
    m |= X["Minimum_of_Luminosity"] > X["Maximum_of_Luminosity"]
    return m
