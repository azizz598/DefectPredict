"""Vérifie que l'environnement DefectPredict est correctement installé."""
import importlib
import os
import shutil
import subprocess
import sys

REQUIRED_PYTHON = (3, 11)
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "seaborn",
            "sklearn", "yaml", "dotenv", "requests", "pytest"]


def check_python() -> bool:
    ok = sys.version_info[:2] == REQUIRED_PYTHON
    print(f"[{'OK' if ok else 'KO'}] Python {sys.version.split()[0]} ({sys.executable})")
    return ok


def check_packages() -> bool:
    all_ok = True
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"[OK] {name:<11} {getattr(mod, '__version__', '?')}")
        except ImportError as exc:
            print(f"[KO] {name:<11} {exc}")
            all_ok = False
    return all_ok


def check_cli(cmd: str) -> bool:
    # Cherche d'abord dans le venv courant (dvc y est installé), puis dans le PATH
    venv_scripts = os.path.dirname(sys.executable)
    path = shutil.which(cmd, path=venv_scripts) or shutil.which(cmd)
    if not path:
        print(f"[KO] {cmd} introuvable")
        return False
    out = subprocess.run([path, "--version"], capture_output=True, text=True)
    first = (out.stdout or out.stderr).strip().splitlines()[0]
    print(f"[OK] {cmd:<11} {first}")
    return True


if __name__ == "__main__":
    results = [check_python(), check_packages(), check_cli("git"), check_cli("dvc")]
    print("\nEnvironnement prêt." if all(results) else "\nCertains contrôles ont échoué.")
    sys.exit(0 if all(results) else 1)
