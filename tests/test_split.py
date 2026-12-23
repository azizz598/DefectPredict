"""Tests de la séparation Train/Test (src/data/split.py), sur les vraies données préparées."""
import pandas as pd
import pytest

from src.data.load_raw import ROOT
from src.data.split import split_dataset

DATASET = ROOT / "data" / "processed" / "dataset.csv"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="lancer prepare.py ou dvc repro")
T = "Fault_Type"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATASET)


def test_sizes_and_no_overlap(df):
    X_tr, X_te, y_tr, y_te = split_dataset(df, T, 0.2, 42)
    assert len(X_tr) + len(X_te) == len(df)
    assert len(X_te) == round(0.2 * len(df)) or len(X_te) == int(0.2 * len(df)) + 1
    assert not set(X_tr.index) & set(X_te.index)


def test_target_not_in_features_and_order_kept(df):
    X_tr, X_te, *_ = split_dataset(df, T, 0.2, 42)
    expected = [c for c in df.columns if c != T]
    assert T not in X_tr.columns
    assert list(X_tr.columns) == expected == list(X_te.columns)


def test_stratification_preserves_class_proportions(df):
    _, _, y_tr, y_te = split_dataset(df, T, 0.2, 42)
    for cls, n in df[T].value_counts().items():
        expected_test = n * 0.2
        assert abs((y_te == cls).sum() - expected_test) <= 1, cls  # au plus 1 ligne d'écart


def test_same_seed_gives_same_split(df):
    a = split_dataset(df, T, 0.2, 42)[1].index
    b = split_dataset(df, T, 0.2, 42)[1].index
    c = split_dataset(df, T, 0.2, 7)[1].index
    assert a.equals(b) and not a.equals(c)
