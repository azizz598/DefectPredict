"""Vérifie que les fichiers livrés respectent docs/data_contract.md.

Les valeurs sont écrites en dur volontairement : si le pipeline change, ce test échoue
et oblige à mettre à jour le contrat et à prévenir l'équipe.
"""
import re

import pandas as pd
import pytest
import yaml

from src.data.load_raw import ROOT
from src.data.schema import FEATURES, FLOAT_FEATURES, INTEGER_FEATURES, check_rules

P = ROOT / "data" / "processed"
CONTRACT = (ROOT / "docs" / "data_contract.md").read_text(encoding="utf-8")
# classe -> (train, test)
CLASSES = {"Pastry": (126, 32), "Z_Scratch": (152, 38), "K_Scatch": (313, 78), "Stains": (58, 14),
           "Dirtiness": (44, 11), "Bumps": (321, 81), "Other_Faults": (538, 135)}
needs_data = pytest.mark.skipif(not (P / "X_train.csv").exists(), reason="lancer dvc repro")


def test_contract_lists_features_in_order():
    rows = re.findall(r"^\| (\d+) \| `(\w+)` \| (int64|float64) \|", CONTRACT, flags=re.M)
    assert [name for _, name, _ in rows] == FEATURES
    assert [n for _, n, t in rows if t == "int64"] == INTEGER_FEATURES


def test_contract_md5_match_dvc_lock():
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))
    outs = {o["path"].split("/")[-1]: o["md5"] for s in ("prepare", "split")
            for o in lock["stages"][s]["outs"] if o["path"].startswith("data/")}
    documented = dict(re.findall(r"^\| `(\w+\.csv)` .*`([0-9a-f]{32})` \|$", CONTRACT, flags=re.M))
    assert documented == outs


@needs_data
@pytest.mark.parametrize("part, n, col", [("train", 1552, 0), ("test", 389, 1)])
def test_delivered_files(part, n, col):
    X = pd.read_csv(P / f"X_{part}.csv")
    y = pd.read_csv(P / f"y_{part}.csv")
    assert X.shape == (n, 27) and y.shape == (n, 1)
    assert list(X.columns) == FEATURES and list(y.columns) == ["Fault_Type"]
    assert (X[INTEGER_FEATURES].dtypes == "int64").all() and (X[FLOAT_FEATURES].dtypes == "float64").all()
    assert not X.isna().any().any()
    assert not any(check_rules(X).values())
    assert y["Fault_Type"].value_counts().to_dict() == {c: v[col] for c, v in CLASSES.items()}


@needs_data
def test_x_and_y_rows_are_aligned_with_dataset():
    ds = pd.read_csv(P / "dataset.csv")
    joined = pd.concat([pd.concat([pd.read_csv(P / f"X_{p}.csv"), pd.read_csv(P / f"y_{p}.csv")], axis=1)
                        for p in ("train", "test")])
    key = list(ds.columns)
    pd.testing.assert_frame_equal(joined.sort_values(key).reset_index(drop=True),
                                  ds.sort_values(key).reset_index(drop=True))
