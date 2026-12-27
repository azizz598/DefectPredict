# DefectPredict – Intelligent Predictive Quality Control System

Classification de 7 types de défauts sur des tôles d'acier (UCI Steel Plates Faults).

## Équipe

| Rôle | Responsable |
|---|---|
| Data & Pipeline (données, DVC, DagsHub) | Aziz Jlassi |
| Machine Learning & Tracking (modèles, MLflow) | Hadil Mansour |
| Serving & CI/CD (FastAPI, Docker, GitHub Actions) | Roudaina Mdoukhi |
| Reliability & Monitoring (Evidently, Prometheus) | Sandra Aifa |

## Structure

```
DefectPredict/
├── data/raw/            # dataset original (lecture seule, suivi DVC)
├── data/processed/      # sorties du pipeline
├── notebooks/           # exploration
├── src/data/            # scripts du pipeline de données
├── reports/             # rapports et figures
├── tests/               # tests unitaires
├── requirements.txt     # versions principales figées
└── requirements-lock.txt# environnement complet (pip freeze)
```

## Installation (Windows, PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src\check_env.py
```

Si l'activation est bloquée : `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Données : pipeline DVC

Les données ne sont pas dans Git. Elles sont reconstruites depuis la source officielle UCI, et chaque fichier est vérifié par SHA-256.

```powershell
dvc repro          # download -> validate -> prepare -> split
dvc status         # "Data and pipelines are up to date."
dvc metrics show   # validation + distribution train/test
python -m pytest -q
```

Exploration (hors pipeline) : `python src\data\explore.py`

| Fichier produit | Contenu |
|---|---|
| `data/processed/dataset.csv` | 1 941 lignes : 27 variables + `Fault_Type` |
| `data/processed/X_train.csv`, `y_train.csv` | 1 552 lignes (80 %, stratifié, random_state 42) |
| `data/processed/X_test.csv`, `y_test.csv` | 389 lignes (20 %) |

- Rapport d'exploration : [reports/data_exploration_report.md](reports/data_exploration_report.md)
- Pipeline de données : [docs/data_pipeline.md](docs/data_pipeline.md)
- Contrat de données (variables, cible, règles de changement) : [docs/data_contract.md](docs/data_contract.md)
- Paramètres : [params.yaml](params.yaml)

