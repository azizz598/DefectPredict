"""Tests de construction de Fault_Type.

Les petits tableaux ci-dessous sont des cas de test unitaires (fixtures) pour vérifier
la logique : ils ne remplacent jamais le dataset officiel. Le dernier test utilise les vraies données.
"""
import pandas as pd
import pytest

from src.data.load_raw import CLASS_COLUMNS, DATA_FILE, load_raw
from src.data.target import TargetValidationError, build_fault_type

CLS = ["A", "B", "C"]


def frame(rows):
    return pd.DataFrame([{"f1": i, "f2": i * 10, **dict(zip(CLS, r))} for i, r in enumerate(rows)])


def test_one_label_per_row_builds_target_and_drops_class_columns():
    df = frame([(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    out, rep = build_fault_type(df, CLS)
    assert list(out.columns) == ["f1", "f2", "Fault_Type"]
    assert out["Fault_Type"].tolist() == ["A", "B", "C"]
    assert rep.n_rows_out == 3 and rep.class_counts == {"A": 1, "B": 1, "C": 1}


def test_original_dataframe_is_not_modified():
    df = frame([(1, 0, 0), (0, 1, 0)])
    before = df.copy()
    build_fault_type(df, CLS)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("bad_row", [(0, 0, 0), (1, 1, 0)])
def test_ambiguous_row_raises_by_default(bad_row):
    with pytest.raises(TargetValidationError):
        build_fault_type(frame([(1, 0, 0), bad_row]), CLS)


def test_ambiguous_rows_are_dropped_and_logged_with_drop_policy():
    out, rep = build_fault_type(frame([(1, 0, 0), (0, 0, 0), (1, 1, 0)]), CLS, ambiguous_policy="drop")
    assert rep.rows_with_0_label == [1] and rep.rows_with_2plus_labels == [2]
    assert rep.dropped_rows == [1, 2] and len(out) == 1


def test_missing_class_column_raises():
    with pytest.raises(TargetValidationError, match="absentes"):
        build_fault_type(frame([(1, 0, 0)]).drop(columns="C"), CLS)


def test_non_binary_value_raises():
    with pytest.raises(TargetValidationError, match="non binaires"):
        build_fault_type(frame([(2, 0, 0)]), CLS)


@pytest.mark.skipif(not DATA_FILE.exists(), reason="dataset absent (lancer download.py ou dvc pull)")
def test_real_dataset():
    out, rep = build_fault_type(load_raw(), CLASS_COLUMNS)
    assert out.shape == (1941, 28)
    assert rep.rows_with_0_label == [] and rep.rows_with_2plus_labels == []
    assert sum(rep.class_counts.values()) == 1941
    assert set(out["Fault_Type"].cat.categories) == set(CLASS_COLUMNS)
