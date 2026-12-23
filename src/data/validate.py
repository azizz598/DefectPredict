"""Stage 1 – Data Validation : contrôle le dataset brut AVANT toute transformation.

Contrôles : intégrité (SHA-256), noms et nombre de colonnes, nombre de lignes,
structure de chaque ligne, types numériques, valeurs manquantes, colonnes de classes
(binaires, un label par ligne), règles physiques du schéma.

Sortie : reports/validation_report.json. Code de sortie 1 si un contrôle échoue,
ce qui arrête `dvc repro` avant la préparation.

Usage :
    python src/data/validate.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load_raw import DATA_FILE, NAMES_FILE, RAW_DIR, ROOT, read_column_names  # noqa: E402
from src.data.schema import FEATURES, check_rules  # noqa: E402

REPORT = ROOT / "reports" / "validation_report.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_checks(params: dict) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, passed: bool, detail="") -> bool:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        return passed

    class_cols = params["target"]["class_columns"]
    v = params["validation"]

    # 1. Présence et intégrité des fichiers
    for name, ref in params["download"]["sha256"].items():
        path = RAW_DIR / name
        if not add(f"file_exists:{name}", path.exists()):
            continue
        got = sha256(path)
        add(f"sha256:{name}", got == ref, got)
    if not (DATA_FILE.exists() and NAMES_FILE.exists()):
        return checks

    # 2. Colonnes
    names = read_column_names()
    expected_names = FEATURES + class_cols
    add("column_count", len(names) == v["expected_columns"], len(names))
    add("column_names_match_schema", names == expected_names,
        {"missing": [c for c in expected_names if c not in names],
         "unexpected": [c for c in names if c not in expected_names]})

    # 3. Structure de chaque ligne (avant pandas, pour détecter une ligne mal formée)
    lines = [ln for ln in DATA_FILE.read_text(encoding="ascii").splitlines() if ln.strip()]
    bad_lines = [i for i, ln in enumerate(lines) if len(ln.split("\t")) != len(names)]
    add("row_count", len(lines) == v["expected_rows"], len(lines))
    add("fields_per_line", not bad_lines, {"bad_line_indexes": bad_lines[:20]})

    # 4. Types, valeurs manquantes
    df = pd.read_csv(DATA_FILE, sep="\t", header=None, names=names)
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    add("all_columns_numeric", not non_numeric, non_numeric)
    na = df.isna().sum()
    add("no_missing_values", na.sum() == 0, {c: int(n) for c, n in na.items() if n})

    # 5. Colonnes de classes
    if set(class_cols) <= set(df.columns):
        cls = df[class_cols]
        non_bin = {c: sorted(set(cls[c].dropna().unique()) - {0, 1}) for c in class_cols}
        add("class_columns_binary", not any(non_bin.values()), {c: x for c, x in non_bin.items() if x})
        n_labels = cls.sum(axis=1)
        add("exactly_one_label_per_row", (n_labels == 1).all(),
            {"rows_0_label": int((n_labels == 0).sum()), "rows_2plus_labels": int((n_labels >= 2).sum())})

    # 6. Règles physiques du schéma
    if not non_numeric:
        violations = {k: n for k, n in check_rules(df).items() if n}
        add("schema_rules", not violations, violations)
    return checks


def main() -> int:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    checks = run_checks(params)
    failed = [c["check"] for c in checks if not c["passed"]]
    report = {"passed": not failed, "n_checks": len(checks), "n_failed": len(failed),
              "failed": failed, "checks": checks}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    for c in checks:
        print(f"[{'OK' if c['passed'] else 'KO'}] {c['check']}")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} contrôles réussis")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
