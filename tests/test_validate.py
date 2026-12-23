"""Tests du Stage 1 (validate.py) et du contrôle d'intégrité du téléchargement."""
import copy

import pytest
import yaml

from src.data.download import IntegrityError, check
from src.data.load_raw import DATA_FILE, ROOT
from src.data.validate import run_checks

PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
needs_data = pytest.mark.skipif(not DATA_FILE.exists(), reason="lancer dvc repro")


def failed(checks):
    return [c["check"] for c in checks if not c["passed"]]


@needs_data
def test_real_raw_data_passes_all_checks():
    checks = run_checks(PARAMS)
    assert failed(checks) == [] and len(checks) == 15


@needs_data
def test_sha256_mismatch_is_detected():
    p = copy.deepcopy(PARAMS)
    p["download"]["sha256"]["Faults.NNA"] = "0" * 64
    assert failed(run_checks(p)) == ["sha256:Faults.NNA"]


@needs_data
def test_unexpected_row_count_is_detected():
    p = copy.deepcopy(PARAMS)
    p["validation"]["expected_rows"] = 2000
    assert "row_count" in failed(run_checks(p))


@needs_data
def test_renamed_class_column_is_detected():
    p = copy.deepcopy(PARAMS)
    p["target"]["class_columns"] = [c.replace("K_Scatch", "K_Scratch") for c in p["target"]["class_columns"]]
    assert "column_names_match_schema" in failed(run_checks(p))


def test_download_integrity_check_rejects_modified_bytes():
    expected = {"f.txt": "a" * 64}
    with pytest.raises(IntegrityError):
        check("f.txt", b"contenu modifie", expected)
