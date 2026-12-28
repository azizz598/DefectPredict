"""
Etape 6 : Enregistrement complet des experiences dans MLflow (experience : DefectPredict).
Enregistre pour chaque modele :
  - algorithme, tags (famille, domain features, weighting, version du dataset)
  - hyperparametres
  - metriques CV 5-fold (mean/std/train/overfit_gap) + Test (Accuracy, Precision, Recall,
    Macro F1, Weighted F1, Balanced Accuracy)
  - temps d'entrainement (fit_time_sec, cv_time_sec)
  - artefacts : matrice de confusion PNG, rapport par classe JSON, ordre des classes
  - modele entraine (Pipeline complet) avec signature MLflow


Responsable : Hadil Mansour
"""

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.evaluation.metrics import (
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
from src.models.tune_and_compare import (
    build_domain_preprocessor,
    compute_sample_weights,
)
from src.utils.mlflow_config import (
    configure_mlflow,
    get_dataset_version_hash,
    get_ui_command,
)

ROOT = Path(__file__).resolve().parents[2]
REPORTS_ML = ROOT / "reports" / "ml"


def get_experiments(n_classes: int, random_state: int = 42) -> list[dict[str, Any]]:
    """Selection complete des modeles (baselines + meilleurs candidats etape 5)."""
    return [
        {
            "run_name": "Dummy_MostFrequent",
            "stage": "baseline",
            "family": "Dummy",
            "use_domain": False,
            "scale": True,
            "weight_power": 0.0,
            "estimator": DummyClassifier(strategy="most_frequent"),
        },
        {
            "run_name": "LogisticRegression_Balanced",
            "stage": "baseline",
            "family": "Linear",
            "use_domain": False,
            "scale": True,
            "weight_power": 0.0,
            "estimator": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        },
        {
            "run_name": "DecisionTree_Balanced",
            "stage": "baseline",
            "family": "Tree",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": DecisionTreeClassifier(
                max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=random_state
            ),
        },
        {
            "run_name": "RandomForest_Default",
            "stage": "baseline",
            "family": "RandomForest",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1),
        },
        {
            "run_name": "RandomForest_Balanced",
            "stage": "baseline",
            "family": "RandomForest",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=random_state, n_jobs=-1
            ),
        },
        {
            "run_name": "ExtraTrees_Tuned_Domain35_Balanced",
            "stage": "tuned",
            "family": "ExtraTrees",
            "use_domain": True,
            "scale": False,
            "weight_power": 0.0,
            "estimator": ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=2, max_features=0.5,
                class_weight="balanced_subsample", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "run_name": "HistGB_Domain35_Balanced",
            "stage": "tuned",
            "family": "HistGradientBoosting",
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
            "run_name": "XGBoost_Default",
            "stage": "baseline",
            "family": "XGBoost",
            "use_domain": False,
            "scale": False,
            "weight_power": 0.0,
            "estimator": XGBClassifier(
                objective="multi:softprob", num_class=n_classes,
                n_estimators=300, learning_rate=0.05, max_depth=5,
                subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                tree_method="hist", random_state=random_state, n_jobs=-1,
            ),
        },
        {
            "run_name": "XGB_Reg_27_SqrtBalanced",
            "stage": "tuned_candidate",
            "family": "XGBoost",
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
            "run_name": "XGB_Default_Domain35_Unweighted",
            "stage": "tuned_candidate",
            "family": "XGBoost",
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
    ]


def build_pipeline(exp: dict[str, Any]) -> Pipeline:
    prep = (
        build_domain_preprocessor(scale=exp["scale"])
        if exp["use_domain"]
        else get_preprocessor(scale=exp["scale"])
    )
    return Pipeline([("prep", prep), ("model", exp["estimator"])])


def clean_params(raw_params: dict[str, Any]) -> dict[str, str]:
    """Convertit proprement les hyperparametres pour MLflow (valeurs scalaires stringifiees)."""
    cleaned = {}
    for k, v in raw_params.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            cleaned[k] = str(v)
    return cleaned


def main() -> None:
    tracking_uri, exp_name = configure_mlflow()
    dataset_version = get_dataset_version_hash()

    X_train, X_test, y_train, y_test, class_order = load_data()
    y_train_enc = encode_labels(y_train, class_order)
    y_test_enc = encode_labels(y_test, class_order)
    n_classes = len(class_order)
    cv = get_cv_splitter(n_splits=5, random_state=42)

    print("=" * 75)
    print("DefectPredict - Etape 6 : Tracking MLflow")
    print("=" * 75)
    print(f"Tracking URI    : {tracking_uri}")
    print(f"Experience      : {exp_name}")
    print(f"Version dataset : {dataset_version}")
    print("-" * 75)

    experiments = get_experiments(n_classes=n_classes, random_state=42)

    for exp in experiments:
        name = exp["run_name"]
        weight_power = exp["weight_power"]
        print(f">>> MLflow run : {name} ...")

        with mlflow.start_run(run_name=name):
            # Tags metier & tracabilite
            mlflow.set_tags({
                "project": "DefectPredict",
                "owner": "Hadil Mansour",
                "stage": exp["stage"],
                "model_family": exp["family"],
                "use_domain_features": str(exp["use_domain"]),
                "dataset_version": dataset_version,
                "target_name": "Fault_Type",
                "n_features_raw": str(X_train.shape[1]),
            })

            # Hyperparametres
            est_params = clean_params(exp["estimator"].get_params())
            mlflow.log_params({
                "algorithm": type(exp["estimator"]).__name__,
                "use_domain_features": exp["use_domain"],
                "scale_features": exp["scale"],
                "weight_power": weight_power,
                "cv_folds": 5,
                "random_state": 42,
                **{f"model__{k}": v for k, v in est_params.items() if k not in {"n_jobs", "verbosity", "device"}},
            })

            # Validation croisee stratifiee 5-fold (sur X_train uniquement)
            t0 = time.perf_counter()
            cv_f1, cv_rec, cv_bal, cv_acc, cv_tr_f1 = [], [], [], [], []
            for tr_idx, va_idx in cv.split(X_train, y_train_enc):
                pipe_cv = build_pipeline(exp)
                X_tr, y_tr = X_train.iloc[tr_idx], y_train_enc[tr_idx]
                X_va, y_va = X_train.iloc[va_idx], y_train_enc[va_idx]
                if weight_power > 0.0:
                    sw = compute_sample_weights(y_tr, n_classes, weight_power)
                    pipe_cv.fit(X_tr, y_tr, model__sample_weight=sw)
                else:
                    pipe_cv.fit(X_tr, y_tr)
                m_va = compute_metrics(y_va, pipe_cv.predict(X_va), class_order)
                m_tr = compute_metrics(y_tr, pipe_cv.predict(X_tr), class_order)
                cv_f1.append(m_va["f1_macro"])
                cv_rec.append(m_va["recall_macro"])
                cv_bal.append(m_va["balanced_accuracy"])
                cv_acc.append(m_va["accuracy"])
                cv_tr_f1.append(m_tr["f1_macro"])
            cv_time = time.perf_counter() - t0

            # Entrainement final sur tout X_train
            pipe = build_pipeline(exp)
            t1 = time.perf_counter()
            if weight_power > 0.0:
                sw_all = compute_sample_weights(y_train_enc, n_classes, weight_power)
                pipe.fit(X_train, y_train_enc, model__sample_weight=sw_all)
            else:
                pipe.fit(X_train, y_train_enc)
            fit_time = time.perf_counter() - t1

            # Evaluation sur X_test
            y_pred = pipe.predict(X_test)
            test_m = compute_metrics(y_test_enc, y_pred, class_order)
            goals = check_target_goals(test_m)
            per_class = compute_per_class_report(y_test_enc, y_pred, class_order)

            # Enregistrement de toutes les metriques
            mlflow.log_metrics({
                "cv_f1_macro_mean": float(np.mean(cv_f1)),
                "cv_f1_macro_std": float(np.std(cv_f1)),
                "cv_train_f1_macro_mean": float(np.mean(cv_tr_f1)),
                "overfit_gap": float(np.mean(cv_tr_f1) - np.mean(cv_f1)),
                "cv_recall_macro_mean": float(np.mean(cv_rec)),
                "cv_balanced_accuracy_mean": float(np.mean(cv_bal)),
                "cv_accuracy_mean": float(np.mean(cv_acc)),
                "test_accuracy": test_m["accuracy"],
                "test_precision_macro": test_m["precision_macro"],
                "test_precision_weighted": test_m["precision_weighted"],
                "test_recall_macro": test_m["recall_macro"],
                "test_recall_weighted": test_m["recall_weighted"],
                "test_f1_macro": test_m["f1_macro"],
                "test_f1_weighted": test_m["f1_weighted"],
                "test_balanced_accuracy": test_m["balanced_accuracy"],
                "fit_time_sec": fit_time,
                "cv_time_sec": cv_time,
                "meets_all_goals": float(all(goals.values())),
            })

            # Artefacts temporaires envoyes proprement dans MLflow
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                cm_path = save_confusion_matrix(
                    y_test_enc,
                    y_pred,
                    class_order,
                    output_path=tmp_path / f"{name}_confusion_matrix.png",
                    title=f"{name} - Confusion Matrix (Test, n={len(y_test_enc)})",
                )
                report_path = tmp_path / f"{name}_per_class_report.json"
                report_path.write_text(json.dumps(per_class, indent=2, ensure_ascii=False), encoding="utf-8")

                classes_path = tmp_path / "class_order.json"
                classes_path.write_text(json.dumps(class_order, indent=2, ensure_ascii=False), encoding="utf-8")

                mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
                mlflow.log_artifact(str(report_path), artifact_path="evaluation")
                mlflow.log_artifact(str(classes_path), artifact_path="metadata")

            # Enregistrement du modele complet (Pipeline) avec signature
            input_example = X_train.head(3).astype(float)
            signature = infer_signature(input_example, pipe.predict(input_example))
            mlflow.sklearn.log_model(
                sk_model=pipe,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
            )

            print(
                f"    [OK] CV Macro F1={np.mean(cv_f1):.4f} ± {np.std(cv_f1):.4f} | "
                f"Test Acc={test_m['accuracy']:.4f} | Test Macro F1={test_m['f1_macro']:.4f} | "
                f"Test Macro Rec={test_m['recall_macro']:.4f}"
            )

    # Export CSV directement depuis l'API MLflow (trace versionnable dans Git)
    runs_df = mlflow.search_runs(
        experiment_names=[exp_name],
        order_by=["metrics.cv_f1_macro_mean DESC"],
    )
    export_cols = [
        "run_id",
        "tags.mlflow.runName",
        "tags.stage",
        "tags.model_family",
        "tags.use_domain_features",
        "tags.dataset_version",
        "metrics.cv_f1_macro_mean",
        "metrics.cv_f1_macro_std",
        "metrics.overfit_gap",
        "metrics.test_accuracy",
        "metrics.test_f1_macro",
        "metrics.test_recall_macro",
        "metrics.test_balanced_accuracy",
        "metrics.fit_time_sec",
    ]
    present_cols = [c for c in export_cols if c in runs_df.columns]
    REPORTS_ML.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS_ML / "mlflow_runs_summary.csv"
    runs_df[present_cols].to_csv(summary_path, index=False)

    print("\n" + "=" * 75)
    print(f"SUCCES : {len(experiments)} experiences enregistrees dans MLflow ('{exp_name}').")
    print(f"Export CSV : {summary_path}")
    print("\nPour visualiser toutes les experiences dans ton navigateur :")
    print(f"  {get_ui_command(tracking_uri)}")
    print("  Puis ouvre : http://127.0.0.1:5000")
    print("=" * 75)


if __name__ == "__main__":
    main()