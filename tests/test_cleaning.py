"""Tests du nettoyage (clean.py, schema.py) et du préprocesseur (preprocessing.py).

Les cas de test partent de VRAIES lignes du dataset, puis y injectent volontairement
un défaut (doublon, valeur manquante, valeur impossible) pour vérifier la réaction du code.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.data import clean
from src.data.load_raw import CLASS_COLUMNS, DATA_FILE, load_raw
from src.data.preprocessing import build_preprocessor_from_params
from src.data.schema import FEATURES, check_rules
from src.data.target import build_fault_type

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="dataset absent (dvc pull)")
T = "Fault_Type"


@pytest.fixture(scope="module")
def labeled():
    df, _ = build_fault_type(load_raw(), CLASS_COLUMNS)
    return df


def test_real_data_respects_all_schema_rules(labeled):
    assert {k: v for k, v in check_rules(labeled).items() if v} == {}


def test_enforce_types_keeps_expected_dtypes(labeled):
    out, rep = clean.enforce_types(labeled, T)
    assert rep["changed"] == {}
    assert out["Pixels_Areas"].dtype == "int64" and out["Edges_Index"].dtype == "float64"


def test_exact_duplicate_is_dropped(labeled):
    df = pd.concat([labeled.head(5), labeled.head(1)], ignore_index=True)
    out, rep = clean.handle_duplicates(df, T, "drop_exact", "error")
    assert rep["exact_duplicates"] == 1 and len(out) == 5


def test_conflicting_duplicate_raises(labeled):
    twin = labeled.head(1).copy()
    twin[T] = "Bumps" if twin[T].iloc[0] != "Bumps" else "Stains"
    df = pd.concat([labeled.head(3), twin], ignore_index=True)
    with pytest.raises(clean.CleaningError, match="labels différents"):
        clean.handle_duplicates(df, T, "drop_exact", "error")


def test_missing_values_are_kept_not_imputed(labeled):
    df = labeled.head(10).copy()
    df.loc[df.index[0], "Edges_Index"] = np.nan
    out, rep = clean.handle_missing(df, T, "keep")
    assert rep["total"] == 1 and out["Edges_Index"].isna().sum() == 1


def test_physical_rule_violation_raises(labeled):
    df = labeled.head(10).copy()
    df.loc[df.index[0], "Maximum_of_Luminosity"] = 300  # impossible en niveaux de gris 8 bits
    with pytest.raises(clean.CleaningError, match="Maximum_of_Luminosity"):
        clean.handle_rule_violations(df, "error")


def test_outlier_summary_does_not_modify_data(labeled):
    before = labeled.copy()
    rep = clean.outlier_summary(labeled, FEATURES)
    pd.testing.assert_frame_equal(labeled, before)
    assert rep["action"] == "kept" and rep["rows_with_any_outlier"] > 0


def test_preprocessor_learns_only_from_train(labeled):
    X, y = labeled[FEATURES], labeled[T]
    X_tr, X_te, *_ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    prep = build_preprocessor_from_params().fit(X_tr)
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    cols = prep.transformers_[1][2]
    np.testing.assert_allclose(scaler.mean_, X_tr[cols].mean().values)       # moyennes du train
    assert not np.allclose(scaler.mean_, X[cols].mean().values)               # pas du dataset complet
    assert prep.transform(X_te).shape == (len(X_te), len(FEATURES))
