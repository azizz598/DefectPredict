"""Stage 0 – Download : télécharge le dataset officiel Steel Plates Faults (UCI id 198).

Source unique des données du projet (option B : pas de remote DVC). Le pipeline est
reproductible car chaque fichier est comparé à une empreinte SHA-256 figée dans params.yaml :
si UCI change le fichier, on s'arrête au lieu de continuer avec d'autres données.

Sorties (data/raw/) : steel_plates_faults.zip, Faults.NNA, Faults27x7_var, manifest.json

Usage :
    python src/data/download.py            # (dans le pipeline : dvc repro)
    python src/data/download.py --force    # retélécharge même si les fichiers existent
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
ZIP_NAME = "steel_plates_faults.zip"
MANIFEST = RAW_DIR / "manifest.json"


class IntegrityError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["download"]


def check(name: str, data: bytes, expected: dict[str, str]) -> str:
    digest = sha256_bytes(data)
    if name in expected and digest != expected[name]:
        raise IntegrityError(f"{name} : SHA-256 {digest} différent de la référence {expected[name]}")
    return digest


def download(force: bool = False) -> None:
    p = load_params()
    url, expected = p["url"], p["sha256"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / ZIP_NAME

    if zip_path.exists() and not force:
        print(f"[SKIP] {ZIP_NAME} déjà présent")
        content = zip_path.read_bytes()
    else:
        print(f"[GET ] {url}")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        content = resp.content
    check(ZIP_NAME, content, expected)  # vérifié AVANT d'écrire quoi que ce soit
    zip_path.write_bytes(content)

    hashes = {ZIP_NAME: sha256_bytes(content)}
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for member in zf.namelist():
            if Path(member).name != member:  # refuse les chemins imbriqués / ../
                raise IntegrityError(f"Entrée inattendue dans le zip : {member}")
            data = zf.read(member)
            hashes[member] = check(member, data, expected)
            (RAW_DIR / member).write_bytes(data)
            print(f"[OK  ] {member} ({len(data):,} octets, SHA-256 conforme)")

    missing = sorted(set(expected) - set(hashes))
    if missing:
        raise IntegrityError(f"Fichiers attendus absents du zip : {missing}")

    # Manifeste déterministe (pas d'horodatage) -> même contenu à chaque exécution
    manifest = {"source": url, "files": {n: {"bytes": (RAW_DIR / n).stat().st_size, "sha256": h}
                                         for n, h in sorted(hashes.items())}}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK  ] {MANIFEST.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    try:
        download(parser.parse_args().force)
    except IntegrityError as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        sys.exit(1)
