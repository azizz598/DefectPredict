"""
Etape 5 : Comparaison controlee d'ameliorations (weighting, feature engineering,
regularisation, SVM / HistGradientBoosting / RF / ExtraTrees / XGBoost).

Selection stricte par CV 5-fold Macro F1 (zero leakage : poids et preprocesseur
calcules a l'interieur de chaque fold).

Projet : DefectPredict
Responsable : Hadil Mansour
"""

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from src.data.schema import BINARY_FEATURES, CONTINUOUS_FEATURES
from src.evaluation.metrics import (
    TARGET_GOALS,
    check_target_goals,
    compute_metrics,
    compute_per_class_report,
    save_confusion_matrix,
)
from src.models.data_loader import (
    encode_labels,
    get_cv_splitter,
    get_preprocessor,
    load_data,
    load_params,
)
from src.models.features import DOMAIN_FEATURE_NAMES, add_domain_features

ROOT = Path(__file__).resolve().parents[2]
BASELINE_CSV = ROOT / "reports" / "ml" / "baselines" / "model_comparison.csv"
OUT_DIR = ROOT / "reports" / "ml" / "tuning"


def build_domain_preprocessor(scale: bool = False) -> Pipeline:
    """Pipeline complet : 27 features brutes + 8 features metier -> imputation (+ log1p + scaling)."""
    params = load_params()
    log_cols = list(params["preprocessing"]["log_features"])
    other_cont = [c for c in CONTINUOUS_FEATURES if c not in log_cols] + DOMAIN_FEATURE_NAMES
    bin_cols = list(BINARY_FEATURES)

    def make_num(use_log: bool) -> Pipeline:
        steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
        if use_log:
            steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    ct = ColumnTransformer(
        transformers=[
            ("log_num", make_num(True), log_cols),
            ("num", make_num(False), other_cont),
            ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("domain", FunctionTransformer(add_domain_features, validate=False)),
        ("prep", ct),
    ])


def compute_sample_weights(y: np.ndarray, n_classes: int, power: float) -> np.ndarray:
    """Calcule des poids de classes attenues : w_c = w_balanced ** power (0 = uniforme)."""
    if power <= 0.0:
        return np.ones(len(y), dtype=float)
    present = np.arange(n_classes)
    bal = compute_class_weight(class_weight="balanced", classes=present, y=y)
    powered = np.power(bal, power)
    # Normalisation pour garder une echelle stable (moyenne = 1)
    weights = powered[y]
    return weights / weights.mean()


def make_candidate_specs(n_classes: int, random_state: int = 42) -> list[dict[str, Any]]:
    """Liste controlee de candidats couvrant nos 3 hypotheses."""
    return [
        # --- Hypothese 1 : XGBoost regularise + ponderation progressive (27 features) ---
        {
            "name": "XGB_Reg_27_Unweighted",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=500, learning_rate=0.03, max_depth=4,
                min_child_weight=2, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=0.1, reg_lambda=2.0, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "XGB_Reg_27_SqrtBalanced",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.5,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=500, learning_rate=0.03, max_depth=4,
                min_child_weight=2, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=0.1, reg_lambda=2.0, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "XGB_Reg_27_FullBalanced",
            "use_domain": False,
            "scale": False,
            "weight_power": 1.0,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=500, learning_rate=0.03, max_depth=4,
                min_child_weight=2, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=0.1, reg_lambda=2.0, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "XGB_Deep_27_SqrtBalanced",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.5,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=450, learning_rate=0.03, max_depth=6,
                min_child_weight=2, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=0.2, reg_lambda=3.0, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        # --- Hypothese 2 : Feature engineering geometrique & luminosite (35 features) ---
        {
            "name": "XGB_Reg_Domain35_Unweighted",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.0,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=500, learning_rate=0.03, max_depth=4,
                min_child_weight=2, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=0.1, reg_lambda=2.0, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "XGB_Reg_Domain35_SqrtBalanced",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.5,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=500, learning_rate=0.03, max_depth=4,
                min_child_weight=2, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=0.1, reg_lambda=2.0, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "XGB_Default_Domain35_Unweighted",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.0,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=300, learning_rate=0.05, max_depth=5,
                subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        # --- Hypothese 3 : Autres familles complementaires ---
        {
            "name": "HistGB_27_Balanced",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_depth=6,
                min_samples_leaf=10, l2_regularization=1.0,
                class_weight="balanced", random_state=random_state,
            ),
        },
        {
            "name": "HistGB_Domain35_Balanced",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.0,
            "estimator": HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_depth=6,
                min_samples_leaf=10, l2_regularization=1.0,
                class_weight="balanced", random_state=random_state,
            ),
        },
        {
            "name": "RF_Tuned_27_Balanced",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": RandomForestClassifier(
                n_estimators=500, max_depth=18, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample",
                random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "RF_Tuned_Domain35_Balanced",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.0,
            "estimator": RandomForestClassifier(
                n_estimators=500, max_depth=18, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample",
                random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "ExtraTrees_Tuned_Domain35_Balanced",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.0,
            "estimator": ExtraTreesClassifier(
                n_estimators=500, max_depth=None, min_samples_leaf=2,
                max_features=0.5, class_weight="balanced_subsample",
                random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "name": "SVC_RBF_27_Balanced",
            "use_domain": False,
            "scale": True,
            "weight_power": 0.0,
            "estimator": SVC(
                C=3.0, kernel="rbf", gamma="scale",
                class_weight="balanced", probability=True, random_state=random_state,
            ),
        },
        {
            "name": "SVC_RBF_Domain35_Balanced",
            "use_domain": True,
            "scale": True,
            "weight_power": 0.0,
            "estimator": SVC(
                C=3.0, kernel="rbf", gamma="scale",
                class_weight="balanced", probability=True, random_state=random_state,
            ),
        },
    ]


def build_pipeline(spec: dict[str, Any]) -> Pipeline:
    """Construit un sklearn Pipeline frais (non ajuste)."""
    prep = (
        build_domain_preprocessor(scale=spec["scale"])
        if spec["use_domain"]
        else get_preprocessor(scale=spec["scale"])
    )
    return Pipeline([("prep", prep), ("model", spec["estimator"])])


def save_tuning_chart(df: pd.DataFrame, baseline_cv: float, output_path: Path) -> None:
    plot_df = df.sort_values("cv_f1_macro_mean", ascending=True)
    y_pos = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ["#10B981" if v >= baseline_cv else "#64748B" for v in plot_df["cv_f1_macro_mean"]]
    ax.barh(y_pos, plot_df["cv_f1_macro_mean"], xerr=plot_df["cv_f1_macro_std"], capsize=3, color=colors)
    ax.axvline(baseline_cv, color="#2563EB", linestyle="--", linewidth=1.6, label=f"Meilleur baseline ({baseline_cv:.4f})")
    ax.axvline(TARGET_GOALS["f1_macro"], color="#DC2626", linestyle=":", linewidth=1.6, label=f"Objectif indicatif ({TARGET_GOALS['f1_macro']:.2f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=9)
    ax.set_xlim(0.55, 0.92)
    ax.set_xlabel("CV 5-fold Macro F1-score")
    ax.set_title("DefectPredict - Etape 5 : Tuning & Feature Engineering (CV 5-fold)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, class_order = load_data()
    y_train_enc = encode_labels(y_train, class_order)
    y_test_enc = encode_labels(y_test, class_order)
    n_classes = len(class_order)
    cv = get_cv_splitter(n_splits=5, random_state=42)

    baseline_cv = 0.0
    if BASELINE_CSV.exists():
        bdf = pd.read_csv(BASELINE_CSV).sort_values("cv_f1_macro_mean", ascending=False)
        baseline_cv = float(bdf.iloc[0]["cv_f1_macro_mean"])

    specs = make_candidate_specs(n_classes=n_classes, random_state=42)
    rows = []
    per_class_map = {}

    print("=" * 80)
    print(f"DefectPredict - Etape 5 : Tuning & Feature Engineering (Baseline CV={baseline_cv:.4f})")
    print("=" * 80)

    for spec in specs:
        name = spec["name"]
        weight_power = spec["weight_power"]
        print(f"\n>>> Test : {name} (domain={spec['use_domain']}, weight_power={weight_power})")

        cv_f1, cv_rec, cv_bal, cv_acc, cv_tr_f1 = [], [], [], [], []
        t0 = time.perf_counter()
        for tr_idx, va_idx in cv.split(X_train, y_train_enc):
            pipe = build_pipeline(spec)
            X_tr, y_tr = X_train.iloc[tr_idx], y_train_enc[tr_idx]
            X_va, y_va = X_train.iloc[va_idx], y_train_enc[va_idx]

            if weight_power > 0.0:
                sw_tr = compute_sample_weights(y_tr, n_classes, weight_power)
                pipe.fit(X_tr, y_tr, model__sample_weight=sw_tr)
            else:
                pipe.fit(X_tr, y_tr)

            m_va = compute_metrics(y_va, pipe.predict(X_va), class_order)
            m_tr = compute_metrics(y_tr, pipe.predict(X_tr), class_order)
            cv_f1.append(m_va["f1_macro"])
            cv_rec.append(m_va["recall_macro"])
            cv_bal.append(m_va["balanced_accuracy"])
            cv_acc.append(m_va["accuracy"])
            cv_tr_f1.append(m_tr["f1_macro"])
        cv_time = time.perf_counter() - t0

        # Entrainement final sur tout X_train pour mesure sur X_test
        final_pipe = build_pipeline(spec)
        t1 = time.perf_counter()
        if weight_power > 0.0:
            sw_all = compute_sample_weights(y_train_enc, n_classes, weight_power)
            final_pipe.fit(X_train, y_train_enc, model__sample_weight=sw_all)
        else:
            final_pipe.fit(X_train, y_train_enc)
        fit_time = time.perf_counter() - t1

        y_pred = final_pipe.predict(X_test)
        test_m = compute_metrics(y_test_enc, y_pred, class_order)
        goals = check_target_goals(test_m)
        per_class_map[name] = compute_per_class_report(y_test_enc, y_pred, class_order)

        row = {
            "model": name,
            "use_domain": bool(spec["use_domain"]),
            "scale": bool(spec["scale"]),
            "weight_power": float(weight_power),
            "cv_f1_macro_mean": round(float(np.mean(cv_f1)), 4),
            "cv_f1_macro_std": round(float(np.std(cv_f1)), 4),
            "cv_train_f1_macro_mean": round(float(np.mean(cv_tr_f1)), 4),
            "overfit_gap": round(float(np.mean(cv_tr_f1) - np.mean(cv_f1)), 4),
            "cv_recall_macro_mean": round(float(np.mean(cv_rec)), 4),
            "cv_bal_acc_mean": round(float(np.mean(cv_bal)), 4),
            "cv_acc_mean": round(float(np.mean(cv_acc)), 4),
            "test_accuracy": round(test_m["accuracy"], 4),
            "test_precision_macro": round(test_m["precision_macro"], 4),
            "test_recall_macro": round(test_m["recall_macro"], 4),
            "test_f1_macro": round(test_m["f1_macro"], 4),
            "test_f1_weighted": round(test_m["f1_weighted"], 4),
            "test_balanced_accuracy": round(test_m["balanced_accuracy"], 4),
            "fit_time_sec": round(fit_time, 3),
            "cv_time_sec": round(cv_time, 3),
            "meets_all_goals": bool(all(goals.values())),
        }
        rows.append(row)
        print(
            f"    CV Macro F1: {row['cv_f1_macro_mean']:.4f} ± {row['cv_f1_macro_std']:.4f} "
            f"(gap={row['overfit_gap']:+.4f}) | Test Acc: {row['test_accuracy']:.4f} | "
            f"Test Macro F1: {row['test_f1_macro']:.4f} | Test Macro Rec: {row['test_recall_macro']:.4f}"
        )

    df = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "tuning_comparison.csv", index=False)
    with open(OUT_DIR / "per_class_reports.json", "w", encoding="utf-8") as f:
        json.dump(per_class_map, f, indent=2, ensure_ascii=False)
    save_tuning_chart(df, baseline_cv, OUT_DIR / "baseline_vs_tuned.png")

    # Sauvegarder la matrice de confusion du meilleur candidat selon CV Macro F1
    best_row = df.iloc[0]
    best_spec = next(s for s in specs if s["name"] == best_row["model"])
    best_pipe = build_pipeline(best_spec)
    if best_spec["weight_power"] > 0.0:
        sw_all = compute_sample_weights(y_train_enc, n_classes, best_spec["weight_power"])
        best_pipe.fit(X_train, y_train_enc, model__sample_weight=sw_all)
    else:
        best_pipe.fit(X_train, y_train_enc)
    save_confusion_matrix(
        y_test_enc,
        best_pipe.predict(X_test),
        class_order,
        output_path=OUT_DIR / "best_candidate_cm.png",
        title=f"Meilleur candidat (CV) : {best_row['model']} - Test (n={len(y_test_enc)})",
    )

    best_cfg = {
        "best_model": str(best_row["model"]),
        "use_domain": bool(best_row["use_domain"]),
        "scale": bool(best_row["scale"]),
        "weight_power": float(best_row["weight_power"]),
        "baseline_cv_f1_macro": baseline_cv,
        "cv_delta_vs_baseline": round(float(best_row["cv_f1_macro_mean"] - baseline_cv), 4),
        "metrics": best_row.to_dict(),
        "per_class_test": per_class_map[str(best_row["model"])],
        "estimator_params": {
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in best_spec["estimator"].get_params().items()
        },
    }
    with open(OUT_DIR / "best_candidate_config.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("TABLEAU COMPARATIF ETAPE 5 (trie par CV Macro F1 decroissant)")
    print("=" * 80)
    cols = [
        "model", "cv_f1_macro_mean", "cv_f1_macro_std", "overfit_gap",
        "test_accuracy", "test_f1_macro", "test_recall_macro", "test_balanced_accuracy",
    ]
    print(df[cols].to_string(index=False))
    print(f"\nMeilleur candidat (CV) : {best_row['model']} "
          f"(CV Macro F1={best_row['cv_f1_macro_mean']:.4f}, gain vs baseline={best_cfg['cv_delta_vs_baseline']:+.4f})")
    print(f"Detail par classe (Test) pour {best_row['model']} :")
    for cls in class_order:
        c = per_class_map[str(best_row["model"])][cls]
        print(f"  {cls:<14} P={c['precision']:.3f}  R={c['recall']:.3f}  F1={c['f1-score']:.3f}  n={int(c['support'])}")
    print(f"\n[OK] Resultats sauvegardes dans : {OUT_DIR}")


if __name__ == "__main__":
    main()