"""Stage 3 – Data Splitting.

Sépare data/processed/dataset.csv en Train / Test, stratifié sur Fault_Type, avec une
graine fixe (params.yaml -> split). Aucun modèle n'est entraîné ici.

Sorties (data/processed/) :
  X_train.csv, X_test.csv   : 27 variables, même ordre que dataset.csv
  y_train.csv, y_test.csv   : une colonne Fault_Type
  split_index.csv           : row_id (ligne du fichier brut, base 0) -> train / test (traçabilité)
Rapport : reports/split_report.json

Usage :
    python src/data/split.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.load_raw import ROOT  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
IN_FILE = PROCESSED / "dataset.csv"
REPORT = ROOT / "reports" / "split_report.json"


def split_dataset(df: pd.DataFrame, target: str, test_size: float, random_state: int,
                  stratify: bool = True):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state,
                            stratify=y if stratify else None)


def distribution(y: pd.Series, order: list[str]) -> dict:
    counts = y.value_counts().reindex(order, fill_value=0)
    return {c: {"n": int(n), "pct": round(100 * n / len(y), 2)} for c, n in counts.items()}


def save_csv(obj, path: Path) -> None:
    obj.to_csv(path, index=False, lineterminator="\n")


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    s, target = params["split"], params["target"]["name"]
    class_order = params["target"]["class_columns"]

    df = pd.read_csv(IN_FILE)
    if target not in df.columns:
        raise RuntimeError(f"{target} absent de {IN_FILE.name} : lancer d'abord prepare.py")
    # dataset.csv conserve l'ordre du fichier brut (0 ligne retirée à l'étape 4) : l'index = row_id
    df.index.name = "row_id"
    features = [c for c in df.columns if c != target]

    X_train, X_test, y_train, y_test = split_dataset(
        df, target, s["test_size"], s["random_state"], s["stratify"])

    # --- Contrôles -----------------------------------------------------------
    tr, te = set(X_train.index), set(X_test.index)
    assert not tr & te, "Une ligne est à la fois dans train et test"
    assert tr | te == set(df.index), "Des lignes ont été perdues"
    assert list(X_train.columns) == features == list(X_test.columns), "Ordre des variables modifié"
    assert (X_train.index == y_train.index).all() and (X_test.index == y_test.index).all()

    d_all, d_tr, d_te = (distribution(v, class_order) for v in (df[target], y_train, y_test))
    max_gap = max(abs(d_tr[c]["pct"] - d_te[c]["pct"]) for c in class_order)

    # --- Sauvegarde ----------------------------------------------------------
    PROCESSED.mkdir(parents=True, exist_ok=True)
    save_csv(X_train, PROCESSED / "X_train.csv")
    save_csv(X_test, PROCESSED / "X_test.csv")
    save_csv(y_train.to_frame(), PROCESSED / "y_train.csv")
    save_csv(y_test.to_frame(), PROCESSED / "y_test.csv")
    idx = pd.concat([pd.Series("train", index=X_train.index), pd.Series("test", index=X_test.index)])
    idx.sort_index().rename("set").reset_index().to_csv(PROCESSED / "split_index.csv", index=False,
                                                         lineterminator="\n")

    report = {
        "params": s,
        "input": IN_FILE.relative_to(ROOT).as_posix(),
        "n_total": len(df), "n_train": len(X_train), "n_test": len(X_test),
        "n_features": len(features), "features": features, "target": target,
        "class_distribution": {"all": d_all, "train": d_tr, "test": d_te},
        "max_pct_gap_train_vs_test": round(max_gap, 2),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(f"Train : {len(X_train)} lignes | Test : {len(X_test)} lignes | {len(features)} variables")
    print(f"{'Classe':<13}{'Total':>7}{'Train':>8}{'Test':>7}{'%Train':>9}{'%Test':>8}")
    for c in class_order:
        print(f"{c:<13}{d_all[c]['n']:>7}{d_tr[c]['n']:>8}{d_te[c]['n']:>7}"
              f"{d_tr[c]['pct']:>9.2f}{d_te[c]['pct']:>8.2f}")
    print(f"Écart max de proportion train/test : {max_gap:.2f} point(s)")


if __name__ == "__main__":
    main()
