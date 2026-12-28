"""
Entrainement et comparaison des modeles de base (Etape 4).
- Meme split officiel et memes 5 folds stratifies pour tous les modeles
- Preprocesseur d'Aziz encapsule dans chaque Pipeline (zero Data Leakage)
- Sauvegarde des metriques, rapports par classe, matrices de confusion et graphique comparatif

Projet : DefectPredict
Responsable : Hadil Mansour
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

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
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "ml" / "baselines"
CM_DIR = OUT_DIR / "confusion_matrices"


def build_models(n_classes: int, random_state: int = 42) -> dict[str, tuple[Pipeline, str]]:
    """Retourne {nom: (pipeline, description)} pour chaque modele a comparer."""
    specs = {
        "Dummy_MostFrequent": (
            True,
            DummyClassifier(strategy="most_frequent"),
            "Baseline naive (classe majoritaire)",
        ),
        "LogisticRegression_Balanced": (
            True,
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
            "Lineaire multiclasse (balanced, scale=True)",
        ),
        "DecisionTree_Balanced": (
            False,
            DecisionTreeClassifier(
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
            ),
            "Arbre de decision (max_depth=10, balanced)",
        ),
        "RandomForest_Default": (
            False,
            RandomForestClassifier(
                n_estimators=300,
                random_state=random_state,
                n_jobs=-1,
            ),
            "Random Forest 300 arbres (sans ponderation)",
        ),
        "RandomForest_Balanced": (
            False,
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "Random Forest 300 arbres (balanced)",
        ),
        "ExtraTrees_Balanced": (
            False,
            ExtraTreesClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "Extra Trees 300 arbres (balanced)",
        ),
        "XGBoost_Default": (
            False,
            XGBClassifier(
                objective="multi:softprob",
                num_class=n_classes,
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=random_state,
                n_jobs=-1,
            ),
            "XGBoost 300 arbres (lr=0.05, depth=5)",
        ),
    }

    models: dict[str, tuple[Pipeline, str]] = {}
    for name, (use_scale, estimator, desc) in specs.items():
        pipe = Pipeline([
            ("prep", get_preprocessor(scale=use_scale)),
            ("model", estimator),
        ])
        models[name] = (pipe, desc)
    return models


def save_comparison_chart(df: pd.DataFrame, output_path: Path) -> None:
    """Graphique comparatif CV Macro F1 (+/- std) vs Test Macro F1."""
    plot_df = df.sort_values("cv_f1_macro_mean", ascending=True)
    y_pos = np.arange(len(plot_df))
    height = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(
        y_pos + height / 2,
        plot_df["cv_f1_macro_mean"],
        height,
        xerr=plot_df["cv_f1_macro_std"],
        capsize=4,
        label="CV 5-fold Macro F1 (moyenne ± std)",
        color="#2563EB",
    )
    ax.barh(
        y_pos - height / 2,
        plot_df["test_f1_macro"],
        height,
        label="Test Macro F1",
        color="#10B981",
    )
    ax.axvline(
        TARGET_GOALS["f1_macro"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Objectif Macro F1 ({TARGET_GOALS['f1_macro']:.2f})",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Macro F1-score")
    ax.set_title("DefectPredict - Comparaison des modeles de base (CV vs Test)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, class_order = load_data()
    y_train_enc = encode_labels(y_train, class_order)
    y_test_enc = encode_labels(y_test, class_order)
    cv = get_cv_splitter(n_splits=5, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "recall_macro": "recall_macro",
        "balanced_accuracy": "balanced_accuracy",
    }

    models = build_models(n_classes=len(class_order), random_state=42)
    summary_rows = []
    per_class_all = {}

    print("=" * 75)
    print("DefectPredict - Etape 4 : Entrainement et comparaison des baselines")
    print("=" * 75)

    for name, (pipe, desc) in models.items():
        print(f"\n>>> Entrainement : {name} ({desc}) ...")

        # 1. Validation croisee stratifiee 5-fold (sur X_train uniquement)
        t0 = time.perf_counter()
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train_enc,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )
        cv_time = time.perf_counter() - t0

        # 2. Entrainement final sur tout X_train et evaluation sur X_test
        t1 = time.perf_counter()
        pipe.fit(X_train, y_train_enc)
        fit_time = time.perf_counter() - t1

        y_pred = pipe.predict(X_test)
        test_metrics = compute_metrics(y_test_enc, y_pred, class_order)
        goals = check_target_goals(test_metrics)
        per_class = compute_per_class_report(y_test_enc, y_pred, class_order)
        per_class_all[name] = per_class

        # 3. Sauvegarde de la matrice de confusion
        save_confusion_matrix(
            y_test_enc,
            y_pred,
            class_order,
            output_path=CM_DIR / f"{name}_cm.png",
            title=f"{name} - Matrice de confusion (Test, n={len(y_test_enc)})",
        )

        row = {
            "model": name,
            "cv_f1_macro_mean": round(float(cv_res["test_f1_macro"].mean()), 4),
            "cv_f1_macro_std": round(float(cv_res["test_f1_macro"].std()), 4),
            "cv_train_f1_macro_mean": round(float(cv_res["train_f1_macro"].mean()), 4),
            "cv_recall_macro_mean": round(float(cv_res["test_recall_macro"].mean()), 4),
            "cv_bal_acc_mean": round(float(cv_res["test_balanced_accuracy"].mean()), 4),
            "cv_acc_mean": round(float(cv_res["test_accuracy"].mean()), 4),
            "test_accuracy": round(test_metrics["accuracy"], 4),
            "test_precision_macro": round(test_metrics["precision_macro"], 4),
            "test_precision_weighted": round(test_metrics["precision_weighted"], 4),
            "test_recall_macro": round(test_metrics["recall_macro"], 4),
            "test_recall_weighted": round(test_metrics["recall_weighted"], 4),
            "test_f1_macro": round(test_metrics["f1_macro"], 4),
            "test_f1_weighted": round(test_metrics["f1_weighted"], 4),
            "test_balanced_accuracy": round(test_metrics["balanced_accuracy"], 4),
            "fit_time_sec": round(fit_time, 3),
            "cv_time_sec": round(cv_time, 3),
            "meets_all_goals": bool(all(goals.values())),
        }
        summary_rows.append(row)

        print(
            f"    CV Macro F1 : {row['cv_f1_macro_mean']:.4f} ± {row['cv_f1_macro_std']:.4f} "
            f"(Train CV: {row['cv_train_f1_macro_mean']:.4f}) | "
            f"Test Acc: {row['test_accuracy']:.4f} | Test Macro F1: {row['test_f1_macro']:.4f} | "
            f"Test Macro Rec: {row['test_recall_macro']:.4f} | Fit: {row['fit_time_sec']:.2f}s"
        )

    df = pd.DataFrame(summary_rows).sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    with open(OUT_DIR / "per_class_reports.json", "w", encoding="utf-8") as f:
        json.dump(per_class_all, f, indent=2, ensure_ascii=False)

    save_comparison_chart(df, OUT_DIR / "cv_vs_test_f1_macro.png")

    print("\n" + "=" * 75)
    print("TABLEAU COMPARATIF (trie par CV Macro F1 decroissant)")
    print("=" * 75)
    cols_display = [
        "model",
        "cv_f1_macro_mean",
        "cv_f1_macro_std",
        "cv_train_f1_macro_mean",
        "test_accuracy",
        "test_f1_macro",
        "test_recall_macro",
        "test_balanced_accuracy",
        "fit_time_sec",
    ]
    print(df[cols_display].to_string(index=False))

    print("\nObjectifs projet (indicatifs) :")
    print(f"  Accuracy >= {TARGET_GOALS['accuracy']:.2f} | Macro F1 >= {TARGET_GOALS['f1_macro']:.2f} | "
          f"Macro Recall >= {TARGET_GOALS['recall_macro']:.2f} | Balanced Acc >= {TARGET_GOALS['balanced_accuracy']:.2f}")

    best_row = df.iloc[0]
    print(f"\nMeilleur modele baseline selon CV Macro F1 : {best_row['model']} "
          f"(CV={best_row['cv_f1_macro_mean']:.4f}, Test={best_row['test_f1_macro']:.4f})")
    print(f"[OK] Resultats sauvegardes dans : {OUT_DIR}")


if __name__ == "__main__":
    main()