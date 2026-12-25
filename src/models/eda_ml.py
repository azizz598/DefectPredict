"""
Exploration orientee Machine Learning sur le split officiel (X_train / y_train).
Projet : DefectPredict
Responsable : Hadil Mansour
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from sklearn.utils.class_weight import compute_class_weight


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT_DIR = ROOT / "reports" / "ml"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    with open(ROOT / "params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    target_col = params["target"]["name"]
    class_order = params["target"]["class_columns"]

    X_train = pd.read_csv(PROCESSED / "X_train.csv")
    X_test = pd.read_csv(PROCESSED / "X_test.csv")
    y_train = pd.read_csv(PROCESSED / "y_train.csv")[target_col]
    y_test = pd.read_csv(PROCESSED / "y_test.csv")[target_col]

    print("=" * 65)
    print("DefectPredict - EDA Machine Learning (Train uniquement)")
    print("=" * 65)
    print(f"X_train : {X_train.shape} | y_train : {y_train.shape}")
    print(f"X_test  : {X_test.shape}  | y_test  : {y_test.shape}")

    same_cols = list(X_train.columns) == list(X_test.columns)
    same_dtypes = (X_train.dtypes == X_test.dtypes).all()
    print(f"Colonnes identiques (nom + ordre) : {same_cols}")
    print(f"Types identiques Train vs Test    : {same_dtypes}")

    n_nan_train = int(X_train.isna().sum().sum())
    n_nan_test = int(X_test.isna().sum().sum())
    n_inf_train = int(np.isinf(X_train.to_numpy(dtype=float)).sum())
    n_inf_test = int(np.isinf(X_test.to_numpy(dtype=float)).sum())
    constant_cols = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    print(f"NaN (train/test) : {n_nan_train}/{n_nan_test} | Inf : {n_inf_train}/{n_inf_test}")
    print(f"Colonnes constantes (train) : {constant_cols}")

    # Desequilibre et poids de classes 'balanced' (sur y_train uniquement)
    counts = y_train.value_counts().reindex(class_order)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(class_order),
        y=y_train.to_numpy(),
    )
    imbalance_df = pd.DataFrame({
        "class": class_order,
        "train_count": counts.values,
        "train_pct": np.round(counts.values / len(y_train) * 100, 2),
        "balanced_weight": np.round(weights, 3),
        "test_count": y_test.value_counts().reindex(class_order).values,
    })
    imbalance_df.to_csv(OUT_DIR / "class_imbalance.csv", index=False)

    print("\n--- Desequilibre des classes & poids balanced ---")
    print(imbalance_df.to_string(index=False))
    ratio = counts.max() / counts.min()
    print(f"Ratio majoritaire/minoritaire (train) : {ratio:.2f} : 1")

    # Correlations fortes (|r| >= 0.85) sur X_train uniquement
    corr = X_train.corr(method="pearson")
    high_corr_rows = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) >= 0.85:
                high_corr_rows.append({
                    "feature_1": cols[i],
                    "feature_2": cols[j],
                    "pearson_r": round(val, 4),
                    "abs_r": round(abs(val), 4),
                })
    high_corr_df = (
        pd.DataFrame(high_corr_rows)
        .sort_values("abs_r", ascending=False)
        .reset_index(drop=True)
    )
    high_corr_df.to_csv(OUT_DIR / "high_correlations.csv", index=False)

    print("\n--- Paires fortement correlees sur X_train (|r| >= 0.85) ---")
    if high_corr_df.empty:
        print("Aucune paire avec |r| >= 0.85.")
    else:
        print(high_corr_df.to_string(index=False))

    # Asymetrie (skewness) sur X_train uniquement
    skew_series = X_train.skew().sort_values(key=abs, ascending=False)
    skew_df = pd.DataFrame({
        "feature": skew_series.index,
        "skew_train": np.round(skew_series.values, 4),
        "abs_skew": np.round(np.abs(skew_series.values), 4),
    })
    skew_df.to_csv(OUT_DIR / "feature_skewness_train.csv", index=False)

    print("\n--- Top 8 variables les plus asymetriques (X_train) ---")
    print(skew_df.head(8).to_string(index=False))

    # Rapport JSON synthese
    report = {
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "same_columns_order": bool(same_cols),
        "same_dtypes": bool(same_dtypes),
        "nan_train": n_nan_train,
        "nan_test": n_nan_test,
        "inf_train": n_inf_train,
        "inf_test": n_inf_test,
        "constant_cols_train": constant_cols,
        "imbalance_ratio_train": round(float(ratio), 2),
        "n_high_corr_pairs_ge_085": int(len(high_corr_df)),
        "high_corr_pairs": high_corr_rows,
        "log_features_in_params": params["preprocessing"]["log_features"],
        "features": list(X_train.columns),
        "class_order": class_order,
    }
    with open(OUT_DIR / "ml_eda_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Rapports sauvegardes dans : {OUT_DIR}")


if __name__ == "__main__":
    main()
