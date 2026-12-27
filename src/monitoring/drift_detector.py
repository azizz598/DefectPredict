"""Détection de Data Drift avec Evidently AI pour DefectPredict (Sandra Aifa).

Génère un rapport HTML interactif + un résumé JSON exploitables pour la soutenance
et met à jour les métriques Prometheus si nécessaire.

Usage :
    python -m src.monitoring.drift_detector
    python -m src.monitoring.drift_detector --current data/processed/current_data_clean.csv
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy import stats

from src.monitoring.config import (
    CATEGORICAL_FEATURES,
    DEFAULT_CURRENT_DRIFT_CSV,
    DEFAULT_REFERENCE_CSV,
    FEATURE_COLUMNS,
    REPORTS_DIR,
    THRESHOLDS,
)
from src.monitoring.metrics import update_drift_metrics
from src.monitoring.quality_check import check_incoming_data_quality


def _build_and_run_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    html_path: Path,
) -> dict:
    """Exécute DataDriftPreset en typant correctement les variables catégorielles."""
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in reference_df.columns]
    num_cols = [c for c in reference_df.columns if c not in cat_cols]

    try:
        # API Evidently v0.4 - v0.6
        from evidently.metric_preset import DataDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report

        column_mapping = ColumnMapping(
            numerical_features=num_cols,
            categorical_features=cat_cols,
        )
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference_df,
            current_data=current_df,
            column_mapping=column_mapping,
        )
        report.save_html(str(html_path))
        raw_dict = report.as_dict()
        return _parse_v04_summary(raw_dict)
    except ImportError:
        # API Evidently v0.7+
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        data_def = DataDefinition(
            numerical_columns=num_cols,
            categorical_columns=cat_cols,
        )
        ref_ds = Dataset.from_pandas(reference_df, data_definition=data_def)
        cur_ds = Dataset.from_pandas(current_df, data_definition=data_def)

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=ref_ds, current_data=cur_ds)
        snapshot.save_html(str(html_path))
        raw_dict = snapshot.dict()
        return _parse_v07_summary(raw_dict, reference_df, current_df)


def _parse_v04_summary(raw_dict: dict) -> dict:
    """Extrait les indicateurs clés d'un rapport Evidently v0.4–v0.6."""
    metrics = raw_dict.get("metrics", [])
    dataset_drift = False
    drift_share = 0.0
    drifted_columns_count = 0
    total_columns = 0
    drifted_columns: list[str] = []

    for metric in metrics:
        result = metric.get("result", {})
        if "dataset_drift" in result:
            dataset_drift = bool(result.get("dataset_drift", False))
            drift_share = float(result.get("share_of_drifted_columns", 0.0))
            drifted_columns_count = int(result.get("number_of_drifted_columns", 0))
            total_columns = int(result.get("number_of_columns", 0))
        if "drift_by_columns" in result:
            for col_name, col_info in result["drift_by_columns"].items():
                if col_info.get("drift_detected"):
                    drifted_columns.append(col_name)

    return {
        "dataset_drift": dataset_drift,
        "drift_share": round(drift_share, 4),
        "drifted_columns_count": drifted_columns_count,
        "total_columns": total_columns,
        "drifted_columns": sorted(drifted_columns),
    }


def _scipy_drift_fallback(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[list[str], dict[str, float]]:
    """Fallback statistique (KS pour numérique, Chi² pour catégoriel) si besoin."""
    drifted: list[str] = []
    scores: dict[str, float] = {}
    cat_set = set(CATEGORICAL_FEATURES)

    for col in reference_df.columns:
        if col not in current_df.columns:
            continue
        if col in cat_set:
            ref_vc = reference_df[col].astype(str).value_counts()
            cur_vc = current_df[col].astype(str).value_counts()
            cats = sorted(set(ref_vc.index) | set(cur_vc.index))
            table = [
                [int(ref_vc.get(c, 0)) for c in cats],
                [int(cur_vc.get(c, 0)) for c in cats],
            ]
            if len(cats) >= 2:
                stat, p_val, _, _ = stats.chi2_contingency(table)
                scores[col] = round(float(p_val), 5)
                if p_val < alpha:
                    drifted.append(col)
        else:
            r = pd.to_numeric(reference_df[col], errors="coerce").dropna()
            c = pd.to_numeric(current_df[col], errors="coerce").dropna()
            if len(r) > 0 and len(c) > 0:
                ks_stat, p_val = stats.ks_2samp(r, c)
                scores[col] = round(float(ks_stat), 4)
                if p_val < alpha:
                    drifted.append(col)

    return sorted(drifted), scores


def _parse_v07_summary(
    raw_dict: dict,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> dict:
    """Extrait les indicateurs clés d'un rapport Evidently v0.7+.

    Supporte à la fois `metric_id`, `metric_name` et `config` (les clés varient
    selon les sous-versions 0.7.x), avec fallback statistique scipy si vide.
    """
    drift_share = 0.0
    drifted_columns_count = 0
    value_drifts: dict[str, float] = {}
    drifted_from_config: set[str] = set()
    drifted_from_tests: set[str] = set()
    found_count_metric = False

    pvalue_keywords = ("ks", "chi", "z", "g_test", "mannwhitney", "anderson", "fisher", "cramer")

    for metric in raw_dict.get("metrics", []):
        if not isinstance(metric, dict):
            continue
        config = metric.get("config") if isinstance(metric.get("config"), dict) else {}
        metric_id = str(metric.get("metric_id", ""))
        metric_name = str(metric.get("metric_name", ""))
        metric_type = str(config.get("type", ""))
        label = f"{metric_id} {metric_name} {metric_type}"
        value = metric.get("value")

        if "DriftedColumnsCount" in label and isinstance(value, dict):
            found_count_metric = True
            drifted_columns_count = int(round(float(value.get("count", 0))))
            drift_share = float(value.get("share", 0.0))
        elif "ValueDrift" in label and isinstance(value, (int, float)):
            col_name = config.get("column")
            if not col_name:
                m = re.search(r"column=([^,)\s]+)", label)
                if m:
                    col_name = m.group(1).strip("'\"")
            if col_name:
                score = float(value)
                value_drifts[col_name] = score
                threshold = config.get("threshold")
                method = str(config.get("method", "")).lower()
                if isinstance(threshold, (int, float)):
                    is_pvalue = any(k in method for k in pvalue_keywords) and "wasserstein" not in method
                    if (is_pvalue and score < threshold) or (not is_pvalue and score >= threshold):
                        drifted_from_config.add(col_name)

    # Lecture des résultats de tests intégrés (présents dans Evidently v0.7+)
    for test in raw_dict.get("tests", []):
        if not isinstance(test, dict):
            continue
        status = str(test.get("status", "")).upper()
        name = str(test.get("name", ""))
        desc = str(test.get("description", ""))
        if status == "FAIL":
            for col in reference_df.columns:
                if col in name or col in desc:
                    drifted_from_tests.add(col)

    drifted_columns = sorted(drifted_from_tests | drifted_from_config)

    # Si Evidently a trouvé des scores mais pas le flag de test
    if not drifted_columns and drifted_columns_count > 0 and value_drifts:
        ranked = sorted(value_drifts.items(), key=lambda item: item[1], reverse=True)
        drifted_columns = sorted(col for col, _ in ranked[:drifted_columns_count])

    # Fallback robuste : si la structure JSON Evidently n'a pas été reconnue du tout
    if not found_count_metric and not value_drifts:
        fb_drifted, fb_scores = _scipy_drift_fallback(reference_df, current_df)
        drifted_columns = fb_drifted
        value_drifts = fb_scores
        drifted_columns_count = len(fb_drifted)
        drift_share = drifted_columns_count / max(len(reference_df.columns), 1)
    elif drifted_columns and drifted_columns_count == 0:
        drifted_columns_count = len(drifted_columns)
        drift_share = drifted_columns_count / max(len(reference_df.columns), 1)

    dataset_drift = drift_share >= THRESHOLDS["drift_share_warning"]
    return {
        "dataset_drift": dataset_drift,
        "drift_share": round(drift_share, 4),
        "drifted_columns_count": drifted_columns_count,
        "total_columns": len(reference_df.columns),
        "drifted_columns": drifted_columns,
        "column_drift_scores": {k: round(v, 4) for k, v in value_drifts.items()},
    }


def classify_drift_severity(drift_share: float) -> str:
    """Classe le niveau d'alerte selon les seuils définis dans config.py."""
    if drift_share >= THRESHOLDS["drift_share_critical"]:
        return "CRITICAL"
    if drift_share >= THRESHOLDS["drift_share_warning"]:
        return "WARNING"
    return "OK"


def run_drift_check(
    reference_csv: Path = DEFAULT_REFERENCE_CSV,
    current_csv: Path = DEFAULT_CURRENT_DRIFT_CSV,
    output_dir: Path = REPORTS_DIR,
    report_name: str = "data_drift_report",
) -> dict:
    """Compare référence vs courant, sauvegarde HTML/JSON et met à jour Prometheus."""
    if not reference_csv.exists():
        raise FileNotFoundError(
            f"Fichier de référence introuvable : {reference_csv}. "
            "Lance d'abord : python -m src.monitoring.simulate_drift"
        )
    if not current_csv.exists():
        raise FileNotFoundError(
            f"Fichier courant introuvable : {current_csv}. "
            "Lance d'abord : python -m src.monitoring.simulate_drift"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    reference_df = pd.read_csv(reference_csv)
    current_df = pd.read_csv(current_csv)

    # Garde uniquement les features explicatives communes aux deux fichiers
    common_features = [
        col for col in FEATURE_COLUMNS
        if col in reference_df.columns and col in current_df.columns
    ]
    if not common_features:
        common_features = [col for col in reference_df.columns if col in current_df.columns]

    ref_features = reference_df[common_features].copy()
    cur_features = current_df[common_features].copy()

    # Contrôle des 47 règles physiques du contrat d'Aziz sur les données courantes
    quality_result = check_incoming_data_quality(current_df)

    # Convertit explicitement les indicateurs binaires d'acier en type catégoriel
    for cat_col in CATEGORICAL_FEATURES:
        if cat_col in ref_features.columns:
            ref_features[cat_col] = ref_features[cat_col].astype("object")
            cur_features[cat_col] = cur_features[cat_col].astype("object")

    html_path = output_dir / f"{report_name}.html"
    json_path = output_dir / f"{report_name}_summary.json"

    summary = _build_and_run_evidently_report(ref_features, cur_features, html_path)
    summary.update(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "reference_file": str(reference_csv),
            "current_file": str(current_csv),
            "reference_rows": len(ref_features),
            "current_rows": len(cur_features),
            "severity": classify_drift_severity(summary["drift_share"]),
            "html_report": str(html_path),
            "data_quality": quality_result,
        }
    )

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    update_drift_metrics(
        dataset_drift=summary["dataset_drift"],
        drift_share=summary["drift_share"],
        drifted_columns_count=summary["drifted_columns_count"],
    )

    print(f"[OK] Rapport HTML : {html_path}")
    print(f"[OK] Résumé JSON  : {json_path}")
    print(
        f"[RÉSUMÉ] Drift={summary['dataset_drift']} | "
        f"Part={summary['drift_share'] * 100:.1f}% | "
        f"Colonnes en dérive={summary['drifted_columns_count']}/{summary['total_columns']} | "
        f"Sévérité={summary['severity']}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère un rapport de Data Drift Evidently AI pour DefectPredict."
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_CSV)
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT_DRIFT_CSV)
    parser.add_argument("--name", type=str, default="data_drift_report")
    args = parser.parse_args()

    run_drift_check(
        reference_csv=args.reference,
        current_csv=args.current,
        report_name=args.name,
    )


if __name__ == "__main__":
    main()
