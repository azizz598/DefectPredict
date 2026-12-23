"""Exploration (EDA) du dataset brut : calcule les statistiques et génère les figures.

Sorties :
- reports/eda_summary.json         : tous les chiffres utilisés dans le rapport
- reports/descriptive_stats.csv    : statistiques descriptives par variable
- reports/outliers_iqr.csv         : valeurs aberrantes (règle IQR 1.5) par variable
- reports/figures/*.png            : visualisations

Usage :
    python src/data/explore.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : fonctionne en script et en CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load_raw import CLASS_COLUMNS, ROOT, feature_columns, load_raw  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def class_label_analysis(df: pd.DataFrame) -> dict:
    cls = df[CLASS_COLUMNS]
    labels_per_row = cls.sum(axis=1)
    return {
        "unique_values_per_class_column": {c: sorted(cls[c].unique().tolist()) for c in CLASS_COLUMNS},
        "rows_with_0_label": int((labels_per_row == 0).sum()),
        "rows_with_1_label": int((labels_per_row == 1).sum()),
        "rows_with_2plus_labels": int((labels_per_row >= 2).sum()),
        "class_counts": {c: int(cls[c].sum()) for c in CLASS_COLUMNS},
        "class_pct": {c: round(100 * cls[c].mean(), 2) for c in CLASS_COLUMNS},
    }


def outliers_iqr(X: pd.DataFrame) -> pd.DataFrame:
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (X < low) | (X > high)
    return pd.DataFrame({
        "q1": q1, "q3": q3, "iqr": iqr, "lower_fence": low, "upper_fence": high,
        "n_outliers": mask.sum(), "pct_outliers": (100 * mask.mean()).round(2),
        "min": X.min(), "max": X.max(), "skewness": X.skew().round(3),
    }).sort_values("pct_outliers", ascending=False)


def plot_all(df: pd.DataFrame, feats: list[str], fault_type: pd.Series) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Distribution des classes
    counts = df[CLASS_COLUMNS].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#4C72B0")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 8, f"{v} ({100 * v / len(df):.1f}%)", ha="center", fontsize=9)
    ax.set(title="Distribution des 7 classes de défauts", xlabel="", ylabel="Observations")
    fig.tight_layout(); fig.savefig(FIG / "class_distribution.png", dpi=120); plt.close(fig)

    # 2. Histogrammes
    n = len(feats); cols = 6; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.6))
    for ax, c in zip(axes.flat, feats):
        ax.hist(df[c], bins=40, color="#4C72B0"); ax.set_title(c, fontsize=8); ax.tick_params(labelsize=6)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Histogrammes des variables explicatives", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "histograms.png", dpi=110); plt.close(fig)

    # 3. Boxplots (valeurs standardisées pour comparer des échelles très différentes)
    z = (df[feats] - df[feats].mean()) / df[feats].std()
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(data=z, ax=ax, fliersize=1.5, color="#8DA0CB")
    ax.set(title="Boxplots des variables (z-score, pour visualisation uniquement)", ylabel="z-score")
    ax.tick_params(axis="x", rotation=75, labelsize=8)
    fig.tight_layout(); fig.savefig(FIG / "boxplots_zscore.png", dpi=110); plt.close(fig)

    # 4. Matrice de corrélation
    corr = df[feats].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Matrice de corrélation (Pearson) des 27 variables")
    fig.tight_layout(); fig.savefig(FIG / "correlation_matrix.png", dpi=110); plt.close(fig)

    # 5. Répartition de quelques variables par classe
    key = ["Pixels_Areas", "LogOfAreas", "Steel_Plate_Thickness", "Luminosity_Index",
           "Edges_Index", "Orientation_Index"]
    plot_df = df[key].assign(Fault_Type=fault_type.values)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, c in zip(axes.flat, key):
        sns.boxplot(data=plot_df, x="Fault_Type", y=c, ax=ax, fliersize=1.5, color="#66C2A5")
        ax.tick_params(axis="x", rotation=45, labelsize=8); ax.set_xlabel("")
    fig.suptitle("Répartition de variables clés par type de défaut")
    fig.tight_layout(); fig.savefig(FIG / "features_by_class.png", dpi=110); plt.close(fig)

    # 6. Type d'acier
    steel = np.where(df["TypeOfSteel_A300"] == 1, "A300",
                     np.where(df["TypeOfSteel_A400"] == 1, "A400", "aucun"))
    ct = pd.crosstab(fault_type.values, steel)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ct.plot(kind="bar", ax=ax); ax.set(title="Type d'acier par classe", xlabel="", ylabel="Observations")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(FIG / "steel_type_by_class.png", dpi=110); plt.close(fig)


def main() -> None:
    df = load_raw()
    feats = feature_columns(df)
    X = df[feats]
    REPORTS.mkdir(exist_ok=True)

    labels = class_label_analysis(df)
    # Étiquette lisible, UNIQUEMENT pour les graphiques de l'EDA (la vraie création de Fault_Type = étape 3)
    fault_type = df[CLASS_COLUMNS].idxmax(axis=1)

    desc = X.describe().T
    desc["skewness"] = X.skew()
    desc["n_unique"] = X.nunique()
    desc.round(4).to_csv(REPORTS / "descriptive_stats.csv", lineterminator="\n")

    out = outliers_iqr(X)
    out.round(4).to_csv(REPORTS / "outliers_iqr.csv", lineterminator="\n")

    corr = X.corr()
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
             .rename("r").reset_index())
    strong = pairs[pairs["r"].abs() >= 0.9].sort_values("r", key=abs, ascending=False)

    steel_sum = df["TypeOfSteel_A300"] + df["TypeOfSteel_A400"]
    dup_full = int(df.duplicated().sum())
    dup_feat = int(X.duplicated().sum())
    dup_feat_conflict = int(X[X.duplicated(keep=False)]
                            .assign(y=fault_type).groupby(feats)["y"].nunique().gt(1).sum()) if dup_feat else 0

    summary = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "n_features": len(feats),
        "feature_columns": feats,
        "class_columns": CLASS_COLUMNS,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_total": int(df.isna().sum().sum()),
        "missing_per_column_nonzero": {c: int(v) for c, v in df.isna().sum().items() if v},
        "duplicates_full_rows": dup_full,
        "duplicates_feature_rows": dup_feat,
        "duplicates_feature_rows_with_conflicting_label": dup_feat_conflict,
        "labels": labels,
        "binary_features": [c for c in feats if set(X[c].unique()) <= {0, 1}],
        "constant_features": [c for c in feats if X[c].nunique() == 1],
        "steel_type_check": {
            "rows_A300_plus_A400_eq_1": int((steel_sum == 1).sum()),
            "rows_A300_plus_A400_ne_1": int((steel_sum != 1).sum()),
        },
        "geometry_checks": {
            "X_Minimum_gt_X_Maximum": int((df["X_Minimum"] > df["X_Maximum"]).sum()),
            "Y_Minimum_gt_Y_Maximum": int((df["Y_Minimum"] > df["Y_Maximum"]).sum()),
            "Min_Lum_gt_Max_Lum": int((df["Minimum_of_Luminosity"] > df["Maximum_of_Luminosity"]).sum()),
            "negative_Pixels_Areas": int((df["Pixels_Areas"] < 0).sum()),
        },
        "outliers_iqr_top10": out.head(10)[["n_outliers", "pct_outliers", "skewness"]]
                                 .reset_index(names="feature").to_dict(orient="records"),
        "rows_with_any_iqr_outlier": int(((X < out["lower_fence"].reindex(feats))
                                          | (X > out["upper_fence"].reindex(feats))).any(axis=1).sum()),
        "strong_correlations_abs_ge_0_9": strong.round(4).to_dict(orient="records"),
        "highly_skewed_features_abs_gt_2": X.skew()[X.skew().abs() > 2].round(3).sort_values(ascending=False).to_dict(),
    }
    (REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8", newline="\n")

    plot_all(df, feats, fault_type)

    print(f"Dimensions           : {df.shape}")
    print(f"Valeurs manquantes   : {summary['missing_total']}")
    print(f"Doublons (lignes)    : {dup_full} | doublons (variables seules) : {dup_feat}")
    print(f"Lignes 0/1/2+ labels : {labels['rows_with_0_label']}/{labels['rows_with_1_label']}/{labels['rows_with_2plus_labels']}")
    print("Classes              :", labels["class_counts"])
    print(f"Figures              : {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
