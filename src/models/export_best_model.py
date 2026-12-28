"""
Etape 7 : Export officiel du meilleur modele retenu (XGB_Reg_27_SqrtBalanced)
dans models/best_model/ + generation des contrats d'integration pour :
  - Roudaina (FastAPI / Docker) : model.joblib, metadata.json, sample_io.json
  - Sandra (Monitoring / Drift) : monitoring_reference.json

Verifie aussi la parite exacte avant/apres sauvegarde joblib et enregistre le modele
dans le MLflow Model Registry (DefectPredict_BestModel).


Responsable : Hadil Mansour
"""

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.pipeline import Pipeline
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
from src.models.tune_and_compare import compute_sample_weights
from src.utils.mlflow_config import configure_mlflow, get_dataset_version_hash

ROOT = Path(__file__).resolve().parents[2]
BEST_DIR = ROOT / "models" / "best_model"
REPORTS_ML = ROOT / "reports" / "ml"

SELECTED_MODEL_NAME = "XGB_Reg_27_SqrtBalanced"
REGISTRY_MODEL_NAME = "DefectPredict_BestModel"
WEIGHT_POWER = 0.5
RANDOM_STATE = 42


def build_final_pipeline(n_classes: int) -> Pipeline:
    """Pipeline final 100 % standard (aucune dependance custom src/ au chargement)."""
    estimator = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=2,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=0.1,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([
        ("prep", get_preprocessor(scale=False)),
        ("model", estimator),
    ])


def find_mlflow_run_id(exp_name: str, run_name: str) -> str | None:
    """Retrouve le dernier run_id MLflow correspondant au modele selectionne."""
    try:
        runs = mlflow.search_runs(
            experiment_names=[exp_name],
            filter_string=f"tags.mlflow.runName = '{run_name}'",
            order_by=["start_time DESC"],
            max_results=1,
        )
        if not runs.empty:
            return str(runs.iloc[0]["run_id"])
    except Exception:
        pass
    return None


def main() -> None:
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_ML.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, class_order = load_data()
    y_train_enc = encode_labels(y_train, class_order)
    y_test_enc = encode_labels(y_test, class_order)
    n_classes = len(class_order)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_STATE)

    print("=" * 75)
    print(f"DefectPredict - Etape 7 : Export de {SELECTED_MODEL_NAME}")
    print("=" * 75)

    # 1. Recalcul CV 5-fold (traçabilite complete)
    cv_f1, cv_rec, cv_bal, cv_acc, cv_tr_f1 = [], [], [], [], []
    for tr_idx, va_idx in cv.split(X_train, y_train_enc):
        pipe_cv = build_final_pipeline(n_classes)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train_enc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train_enc[va_idx]
        sw_tr = compute_sample_weights(y_tr, n_classes, WEIGHT_POWER)
        pipe_cv.fit(X_tr, y_tr, model__sample_weight=sw_tr)
        m_va = compute_metrics(y_va, pipe_cv.predict(X_va), class_order)
        m_tr = compute_metrics(y_tr, pipe_cv.predict(X_tr), class_order)
        cv_f1.append(m_va["f1_macro"])
        cv_rec.append(m_va["recall_macro"])
        cv_bal.append(m_va["balanced_accuracy"])
        cv_acc.append(m_va["accuracy"])
        cv_tr_f1.append(m_tr["f1_macro"])

    # 2. Entrainement final sur tout X_train
    pipe = build_final_pipeline(n_classes)
    t0 = time.perf_counter()
    sw_all = compute_sample_weights(y_train_enc, n_classes, WEIGHT_POWER)
    pipe.fit(X_train, y_train_enc, model__sample_weight=sw_all)
    fit_time = time.perf_counter() - t0

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)
    test_metrics = compute_metrics(y_test_enc, y_pred, class_order)
    per_class = compute_per_class_report(y_test_enc, y_pred, class_order)
    goals = check_target_goals(test_metrics)

    # 3. Sauvegarde Joblib + verification stricte apres rechargement
    model_path = BEST_DIR / "model.joblib"
    joblib.dump(pipe, model_path)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    reloaded = joblib.load(model_path)
    y_pred_reloaded = reloaded.predict(X_test)
    y_proba_reloaded = reloaded.predict_proba(X_test)
    assert np.array_equal(y_pred, y_pred_reloaded), "Ecart de predictions apres rechargement !"
    assert np.allclose(y_proba, y_proba_reloaded, atol=1e-7), "Ecart de probabilites apres rechargement !"
    print(f"[OK] Modele sauvegarde : {model_path} ({model_size_mb:.2f} Mo)")
    print("[OK] Parite exacte avant/apres joblib.load() verifiee (predict + predict_proba).")

    # 4. Matrice de confusion finale
    cm_path = save_confusion_matrix(
        y_test_enc,
        y_pred,
        class_order,
        output_path=REPORTS_ML / "best_model_cm.png",
        title=f"Modele final : {SELECTED_MODEL_NAME} - Test (n={len(y_test_enc)})",
    )
    print(f"[OK] Matrice de confusion finale : {cm_path}")

    # 5. Association au MLflow Model Registry
    tracking_uri, exp_name = configure_mlflow()
    run_id = find_mlflow_run_id(exp_name, SELECTED_MODEL_NAME)
    registry_version = None
    if run_id:
        try:
            mv = mlflow.register_model(f"runs:/{run_id}/model", REGISTRY_MODEL_NAME)
            registry_version = str(mv.version)
            print(f"[OK] Enregistre dans MLflow Model Registry : {REGISTRY_MODEL_NAME} v{registry_version} (run_id={run_id})")
        except Exception as exc:
            print(f"[INFO] Model Registry ignore : {exc}")
    else:
        print("[INFO] Run MLflow non trouve (verifie mlruns/mlflow.db).")

    # 6. metadata.json (contrat principal pour Roudaina & tracabilite)
    feature_names = list(X_train.columns)
    input_schema = [
        {
            "name": col,
            "order": idx,
            "dtype": str(X_train[col].dtype),
            "nullable": False,
            "train_min": float(X_train[col].min()),
            "train_max": float(X_train[col].max()),
        }
        for idx, col in enumerate(feature_names)
    ]

    metadata = {
        "model_name": SELECTED_MODEL_NAME,
        "registry_name": REGISTRY_MODEL_NAME,
        "registry_version": registry_version,
        "mlflow_experiment": exp_name,
        "mlflow_run_id": run_id,
        "algorithm": "XGBClassifier",
        "pipeline_steps": ["prep (ColumnTransformer: median impute + log1p on 4 features)", "model (XGBClassifier)"],
        "custom_code_required_for_loading": False,
        "selection_rationale": (
            "Statistiquement equivalent en CV 5-fold au 1er candidat XGB_Default_Domain35_Unweighted "
            "(0.8172 vs 0.8228, ecart 0.0056 < std ~0.020), meilleur Macro F1 (0.8266) et Macro Recall "
            "(0.8251) sur le test, et 100 % autonome sur les 27 variables standard pour un deploiement "
            "FastAPI/Docker fiable."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": get_dataset_version_hash(),
        "target_name": "Fault_Type",
        "class_order": class_order,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "input_schema": input_schema,
        "output_schema": {
            "predicted_index": "int (0..6 according to class_order)",
            "predicted_label": "str (one of class_order)",
            "probabilities": "dict[str, float] mapping each label in class_order to probability summing to 1.0",
        },
        "hyperparameters": {
            "weight_power": WEIGHT_POWER,
            "fit_time_sec": round(fit_time, 3),
            **{
                k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                for k, v in pipe.named_steps["model"].get_params().items()
            },
        },
        "metrics": {
            "cv_5fold": {
                "f1_macro_mean": round(float(np.mean(cv_f1)), 4),
                "f1_macro_std": round(float(np.std(cv_f1)), 4),
                "train_f1_macro_mean": round(float(np.mean(cv_tr_f1)), 4),
                "overfit_gap": round(float(np.mean(cv_tr_f1) - np.mean(cv_f1)), 4),
                "recall_macro_mean": round(float(np.mean(cv_rec)), 4),
                "balanced_accuracy_mean": round(float(np.mean(cv_bal)), 4),
                "accuracy_mean": round(float(np.mean(cv_acc)), 4),
            },
            "test": {k: round(v, 4) for k, v in test_metrics.items()},
            "per_class_test": per_class,
        },
        "target_goals": TARGET_GOALS,
        "target_goals_met": goals,
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "mlflow": mlflow.__version__,
        },
        "model_file": "models/best_model/model.joblib",
        "model_size_mb": round(model_size_mb, 3),
    }

    metadata_path = BEST_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Metadonnees sauvegardees : {metadata_path}")

    # 7. sample_io.json (exemple concret entree/sortie pour l'API FastAPI de Roudaina)
    sample_row = X_test.iloc[[0]]
    pred_idx = int(reloaded.predict(sample_row)[0])
    pred_probs = reloaded.predict_proba(sample_row)[0]
    sample_io = {
        "description": "Exemple reel d'entree/sortie (ligne 0 de X_test) pour tester /predict.",
        "input_features": {
            col: (int(val) if np.issubdtype(X_test[col].dtype, np.integer) else float(val))
            for col, val in sample_row.iloc[0].items()
        },
        "expected_model_output": {
            "predicted_index": pred_idx,
            "predicted_label": class_order[pred_idx],
            "probabilities": {
                cls: round(float(prob), 6) for cls, prob in zip(class_order, pred_probs)
            },
        },
        "ground_truth_for_smoke_test": str(y_test.iloc[0]),
    }
    sample_path = BEST_DIR / "sample_io.json"
    sample_path.write_text(json.dumps(sample_io, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Exemple FastAPI sauvegarde : {sample_path}")

    # 8. monitoring_reference.json (contrat de reference Data Drift pour Sandra)
    pred_counts = pd.Series(y_pred).value_counts().reindex(range(n_classes), fill_value=0)
    feature_stats = {}
    for col in feature_names:
        s = X_train[col]
        feature_stats[col] = {
            "dtype": str(s.dtype),
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std()), 6),
            "min": round(float(s.min()), 6),
            "q25": round(float(s.quantile(0.25)), 6),
            "median": round(float(s.median()), 6),
            "q75": round(float(s.quantile(0.75)), 6),
            "max": round(float(s.max()), 6),
        }

    monitoring_ref = {
        "model_name": SELECTED_MODEL_NAME,
        "dataset_version": get_dataset_version_hash(),
        "reference_split": "data/processed/X_train.csv (n=1552)",
        "target_name": "Fault_Type",
        "class_order": class_order,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "baseline_metrics_test": {k: round(v, 4) for k, v in test_metrics.items()},
        "baseline_predicted_class_distribution_test": {
            class_order[i]: {
                "count": int(pred_counts[i]),
                "pct": round(float(pred_counts[i] / len(y_pred) * 100), 2),
            }
            for i in range(n_classes)
        },
        "suggested_alert_thresholds": {
            "accuracy_drop_warning": 0.05,
            "f1_macro_drop_warning": 0.05,
            "recall_macro_drop_warning": 0.05,
        },
        "feature_reference_stats_train": feature_stats,
    }
    mon_path = BEST_DIR / "monitoring_reference.json"
    mon_path.write_text(json.dumps(monitoring_ref, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Reference monitoring sauvegardee : {mon_path}")

    print("\n" + "=" * 75)
    print(f"SUCCES : Modele final et contrats prets dans {BEST_DIR}")
    print(f"  Test Acc={test_metrics['accuracy']:.4f} | Macro F1={test_metrics['f1_macro']:.4f} | "
          f"Macro Recall={test_metrics['recall_macro']:.4f} | Bal Acc={test_metrics['balanced_accuracy']:.4f}")
    print("  Objectifs indicatifs atteints :", goals)
    print("=" * 75)


if __name__ == "__main__":
    main()