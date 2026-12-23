"""Nettoyage du dataset (après création de Fault_Type, AVANT le split).

Règle d'or : rien n'est appris ici à partir des données (pas de moyenne, pas de médiane,
pas d'écart-type). Tout ce qui s'apprend (imputation, standardisation) est dans
src/data/preprocessing.py et sera ajusté sur le train uniquement -> pas de fuite.

Chaque opération renvoie un compte rendu chiffré : aucune ligne n'est retirée en silence.
"""
import numpy as np
import pandas as pd

from src.data.schema import FEATURES, INTEGER_FEATURES, check_rules, violation_mask


class CleaningError(ValueError):
    pass


def enforce_types(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    before = {c: str(t) for c, t in out.dtypes.items()}
    for c in FEATURES:
        out[c] = pd.to_numeric(out[c], errors="raise")
    for c in INTEGER_FEATURES:
        if out[c].isna().any():
            out[c] = out[c].astype("Int64")  # entier nullable si des NaN existent
        elif (out[c] % 1 != 0).any():
            raise CleaningError(f"{c} doit être entier")
        else:
            out[c] = out[c].astype("int64")
    for c in FEATURES:
        if c not in INTEGER_FEATURES:
            out[c] = out[c].astype("float64")
    after = {c: str(t) for c, t in out.dtypes.items()}
    changed = {c: [before[c], after[c]] for c in out.columns if before[c] != after[c] and c != target}
    return out, {"changed": changed}


def handle_missing(df: pd.DataFrame, target: str, policy: str) -> tuple[pd.DataFrame, dict]:
    per_col = df[FEATURES].isna().sum()
    rep = {"total": int(per_col.sum()), "per_column": {c: int(v) for c, v in per_col.items() if v},
           "rows_missing_target_dropped": int(df[target].isna().sum())}
    if rep["total"] and policy == "error":
        raise CleaningError(f"Valeurs manquantes : {rep['per_column']}")
    # Une ligne sans cible est inutilisable pour l'apprentissage supervisé
    return df[df[target].notna()].copy(), rep


def handle_duplicates(df: pd.DataFrame, target: str, policy: str,
                      conflict_policy: str) -> tuple[pd.DataFrame, dict]:
    exact = df.duplicated(subset=FEATURES + [target], keep="first")
    same_x = df.duplicated(subset=FEATURES, keep=False)
    conflict_groups = (df[same_x].groupby(FEATURES, dropna=False)[target].nunique() > 1)
    conflict_rows = df[same_x].merge(conflict_groups[conflict_groups].reset_index()[FEATURES],
                                     on=FEATURES, how="inner") if conflict_groups.any() else df.iloc[0:0]
    rep = {"exact_duplicates": int(exact.sum()), "conflicting_groups": int(conflict_groups.sum()),
           "dropped_exact": 0, "dropped_conflicting": 0}

    out = df
    if policy == "drop_exact" and exact.any():
        out = out[~exact]
        rep["dropped_exact"] = int(exact.sum())
    if rep["conflicting_groups"]:
        if conflict_policy == "error":
            raise CleaningError(f"{rep['conflicting_groups']} groupe(s) de lignes identiques avec des labels différents")
        conflict_mask = out.duplicated(subset=FEATURES, keep=False) & out.set_index(FEATURES).index.isin(
            conflict_rows.set_index(FEATURES).index)
        rep["dropped_conflicting"] = int(conflict_mask.sum())
        out = out[~conflict_mask]
    return out.copy(), rep


def handle_rule_violations(df: pd.DataFrame, policy: str) -> tuple[pd.DataFrame, dict]:
    counts = check_rules(df)
    bad = {k: v for k, v in counts.items() if v}
    rep = {"n_rules": len(counts), "violations": bad, "dropped_rows": 0}
    if bad:
        if policy == "error":
            raise CleaningError(f"Règles du schéma violées : {bad}")
        mask = violation_mask(df)
        rep["dropped_rows"] = int(mask.sum())
        df = df[~mask]
    return df.copy(), rep


def outlier_summary(df: pd.DataFrame, features: list[str]) -> dict:
    """Mesure seulement (politique 'keep') : la donnée n'est pas modifiée."""
    X = df[features].astype(float)
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    mask = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
    return {"rule": "IQR x 1.5", "action": "kept",
            "rows_with_any_outlier": int(mask.any(axis=1).sum()),
            "per_feature": {c: int(v) for c, v in mask.sum().sort_values(ascending=False).items() if v}}


def drop_features(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    unknown = [c for c in cols if c not in FEATURES]
    if unknown:
        raise CleaningError(f"drop_features contient des colonnes inconnues : {unknown}")
    return df.drop(columns=cols).copy(), {"dropped": cols}


def distribution_snapshot(df: pd.DataFrame, features: list[str]) -> dict:
    X = df[features].astype(float)
    return {c: {"mean": round(float(X[c].mean()), 6), "std": round(float(X[c].std()), 6),
                "min": float(X[c].min()), "max": float(X[c].max()),
                "skew": round(float(X[c].skew()), 4)} for c in features if np.isfinite(X[c]).any()}
