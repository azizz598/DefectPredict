"""Construction de la variable cible Fault_Type à partir des colonnes binaires de classes.

Principe : chaque ligne du dataset UCI possède 7 colonnes 0/1 (une par défaut).
On les remplace par UNE colonne catégorielle contenant le nom du défaut.

Les contrôles sont faits AVANT la transformation :
1. les 7 colonnes existent avec leur nom exact ;
2. elles ne contiennent que 0 et 1 ;
3. chaque ligne a exactement un 1 (sinon : ligne ambiguë, traitée selon `ambiguous_policy`).
"""
from dataclasses import dataclass, field

import pandas as pd


class TargetValidationError(ValueError):
    """Les colonnes de classes ne permettent pas de construire une cible fiable."""


@dataclass
class TargetReport:
    n_rows_in: int
    n_rows_out: int
    rows_with_0_label: list[int] = field(default_factory=list)
    rows_with_2plus_labels: list[int] = field(default_factory=list)
    dropped_rows: list[int] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_rows_in": self.n_rows_in,
            "n_rows_out": self.n_rows_out,
            "n_rows_with_0_label": len(self.rows_with_0_label),
            "n_rows_with_2plus_labels": len(self.rows_with_2plus_labels),
            "rows_with_0_label": self.rows_with_0_label,
            "rows_with_2plus_labels": self.rows_with_2plus_labels,
            "dropped_rows": self.dropped_rows,
            "class_counts": self.class_counts,
        }


def validate_class_columns(df: pd.DataFrame, class_columns: list[str]) -> None:
    missing = [c for c in class_columns if c not in df.columns]
    if missing:
        raise TargetValidationError(f"Colonnes de classes absentes : {missing}")
    bad = {c: sorted(set(df[c].dropna().unique()) - {0, 1}) for c in class_columns}
    bad = {c: v for c, v in bad.items() if v}
    if bad:
        raise TargetValidationError(f"Valeurs non binaires dans les classes : {bad}")
    na = df[class_columns].isna().sum()
    if na.any():
        raise TargetValidationError(f"Valeurs manquantes dans les classes : {na[na > 0].to_dict()}")


def build_fault_type(df: pd.DataFrame, class_columns: list[str], target_name: str = "Fault_Type",
                     ambiguous_policy: str = "error") -> tuple[pd.DataFrame, TargetReport]:
    """Renvoie (copie de df avec target_name et SANS les colonnes de classes, rapport)."""
    if ambiguous_policy not in {"error", "drop"}:
        raise ValueError("ambiguous_policy doit valoir 'error' ou 'drop'")
    if target_name in df.columns:
        raise TargetValidationError(f"La colonne {target_name} existe déjà")

    validate_class_columns(df, class_columns)

    labels = df[class_columns].astype(int)
    n_labels = labels.sum(axis=1)
    report = TargetReport(
        n_rows_in=len(df), n_rows_out=0,
        rows_with_0_label=df.index[n_labels == 0].tolist(),
        rows_with_2plus_labels=df.index[n_labels >= 2].tolist(),
    )

    ambiguous = n_labels != 1
    if ambiguous.any():
        if ambiguous_policy == "error":
            raise TargetValidationError(
                f"{int(ambiguous.sum())} ligne(s) ambiguë(s) : "
                f"0 label={report.rows_with_0_label[:10]}, 2+ labels={report.rows_with_2plus_labels[:10]}"
            )
        report.dropped_rows = df.index[ambiguous].tolist()

    keep = ~ambiguous
    out = df.loc[keep].drop(columns=class_columns).copy()  # copie : l'original n'est jamais modifié
    # idxmax renvoie le nom de la colonne qui vaut 1 (unique, garanti par le contrôle ci-dessus)
    out[target_name] = pd.Categorical(labels.loc[keep].idxmax(axis=1), categories=class_columns)

    # Garde-fous anti-fuite de données et de complétude
    assert not set(class_columns) & set(out.columns), "Une colonne de classe est restée dans X"
    assert out[target_name].notna().all(), "Une ligne valide n'a pas de catégorie"

    report.n_rows_out = len(out)
    report.class_counts = {c: int(v) for c, v in out[target_name].value_counts()
                           .reindex(class_columns).items()}
    return out, report
