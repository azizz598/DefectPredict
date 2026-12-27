"""Contrôles de cohérence cités dans reports/data_quality_report.md (vraies données)."""
import numpy as np
import pandas as pd
import pytest

from src.data.load_raw import ROOT

DATASET = ROOT / "data" / "processed" / "dataset.csv"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="lancer dvc repro")


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(DATASET)


def test_geometry_is_consistent(d):
    w, h = d.X_Maximum - d.X_Minimum, d.Y_Maximum - d.Y_Minimum
    assert (w > 0).all() and (h > 0).all()
    assert (d.Pixels_Areas <= w * h).all()
    assert (d.X_Maximum <= d.Length_of_Conveyer).all()


def test_only_two_known_luminosity_anomalies(d):
    mean = d.Sum_of_Luminosity / d.Pixels_Areas
    bad = (mean < d.Minimum_of_Luminosity) | (mean > d.Maximum_of_Luminosity)
    assert d.index[bad].tolist() == [518, 591]


def test_derived_features_match_their_formula(d):
    w, h = d.X_Maximum - d.X_Minimum, d.Y_Maximum - d.Y_Minimum
    formulas = {
        "LogOfAreas": np.log10(d.Pixels_Areas), "Log_X_Index": np.log10(w), "Log_Y_Index": np.log10(h),
        "Empty_Index": 1 - d.Pixels_Areas / (w * h), "Square_Index": np.minimum(w, h) / np.maximum(w, h),
        "Outside_X_Index": w / d.Length_of_Conveyer, "Edges_X_Index": w / d.X_Perimeter,
        "Edges_Y_Index": h / d.Y_Perimeter,
        "Luminosity_Index": d.Sum_of_Luminosity / d.Pixels_Areas / 128 - 1,
    }
    for name, value in formulas.items():
        assert np.abs(d[name] - value).max() < 1e-4, name


def test_no_duplicates_even_ignoring_position(d):
    position = ["X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Fault_Type"]
    assert not d.drop(columns=position).duplicated().any()
