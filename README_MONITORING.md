# DefectPredict — Partie Reliability & Monitoring (Sandra Aifa)

Module complet de **Sandra Aifa (*Reliability & Monitoring Lead*)**, aligné à 100 % sur le contrat officiel d'**Aziz Jlassi** (`azizz598/DefectPredict` — `docs/data_contract.md` v1.0.1) :

* **Plateforme réelle de l'équipe :** GitHub + DVC *(sans remote, `dvc repro` depuis UCI avec SHA-256)* + MLflow en local *(sans DagsHub)*.
* **Python de référence de l'équipe :** Python 3.11 (`numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `pytest==8.3.3`).
* **Contrat de données :** `X_train.csv` (**1 552 lignes**) comme référence, `X_test.csv` (**389 lignes**) comme lot stable sans drift attendu, **27 colonnes dans l'ordre exact** (`TypeOfSteel_A300` #12, `TypeOfSteel_A400` #13), cible `Fault_Type`, **47 règles physiques** (`src/data/schema.py`).

---

## 1. Architecture de ta partie

```text
DefectPredict/
├── src/monitoring/
│   ├── __init__.py
│   ├── config.py                # Importe directement src/data/schema.py + seuils KPI
│   ├── quality_check.py         # Contrôle des 47 règles physiques + valeurs manquantes
│   ├── metrics.py               # Métriques Prometheus réutilisables (pour FastAPI / Roudaina)
│   ├── simulate_drift.py        # Charge X_train/X_test d'Aziz (ou split 80/20 UCI) + drift physique valide
│   ├── drift_detector.py        # Evidently AI (cat/num corrects) + quality_check + Prometheus
│   ├── alert_checker.py         # Moteur d'alertes (OK / WARNING / CRITICAL) + réentraînement
│   ├── dashboard_generator.py   # Dashboard HTML interactif 100 % hors-ligne
│   ├── run_pipeline.py          # Lance toute la chaîne + synthèse Markdown + dashboard
│   └── mock_api.py              # Mini API FastAPI temporaire pour tester /metrics
├── monitoring/
│   ├── prometheus.yml
│   ├── alerts.yml               # 7 règles d'alerte PromQL
│   ├── docker-compose.monitoring.yml  # Prometheus (:9090) + Grafana (:3000)
│   ├── grafana/                 # Datasource + dashboard pré-configurés
│   ├── MONITORING_STRATEGY.md   # Stratégie alignée sur le dépôt d'Aziz
│   └── reports/                 # Rapports générés (HTML, JSON, Markdown)
├── tests/
│   └── test_monitoring.py       # 8 tests unitaires (contrat Aziz + 47 règles + drift + alertes)
├── DefectPredict_Monitoring_Colab.ipynb  # Exécution complète en ligne sur Google Colab
├── requirements-monitoring.txt  # Dépendances compatibles avec requirements.txt d'Aziz
└── setup_local.ps1              # Script d'installation et lancement Windows
```

---

## 2. Exécuter ta partie

### Option A — En ligne sur Google Colab *(sans rien installer)*
1. Importe `DefectPredict_Monitoring_Colab.ipynb` sur Google Colab.
2. Clique sur **Runtime → Run all** *(Exécution → Tout exécuter)*.
3. Récupère `defectpredict_dashboard.html` et `DefectPredict_Monitoring_Reports.zip`.

### Option B — Dans le dépôt d'équipe `azizz598/DefectPredict` *(Windows + Python 3.11)*
```powershell
git clone https://github.com/azizz598/DefectPredict.git
cd DefectPredict
git checkout -b monitoring/evidently-prometheus

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-monitoring.txt

dvc repro                                  # génère X_train.csv (1 552) et X_test.csv (389) d'Aziz
python -m pytest tests/test_monitoring.py -v
python -m src.monitoring.run_pipeline      # utilise automatiquement X_train et X_test !
```

---

## 3. Quels fichiers ajouter dans ta Pull Request GitHub (`monitoring/evidently-prometheus`)

À copier **sans toucher aux fichiers d'Aziz** (`src/data/`, `dvc.yaml`, `dvc.lock`, `params.yaml`, `data/`, `docs/`) :
* `src/monitoring/` *(dossier complet)*
* `monitoring/` *(dossier complet, hors rapports HTML temporaires si souhaité)*
* `tests/test_monitoring.py`
* `requirements-monitoring.txt`
* `README_MONITORING.md`
* *(optionnel)* `DefectPredict_Monitoring_Colab.ipynb`

> **Rappel du README d'Aziz :** ne jamais commiter `data/raw/*` ni `data/processed/*` ni `.env`, et annoncer les nouveaux paquets (`evidently`, `prometheus-client`, `fastapi`, `uvicorn`) avant fusion dans `main`.

---

## 4. Points d'intégration avec Hadil & Roudaina *(dès qu'elles fusionnent leurs branches)*

* **Hadil (*ML & MLflow local*) :** appeler `update_model_performance(accuracy, macro_recall, macro_f1, model_version)` ou passer les métriques à `alert_checker.py` (en notant le hash Git + MD5 de `X_train.csv`).
* **Roudaina (*FastAPI, Docker, GitHub Actions*) :** importer `src/monitoring/metrics.py` et `src/monitoring/quality_check.py` dans sa vraie API FastAPI :
  * valider les 27 variables entrantes (dans l'ordre exact d'Aziz),
  * exposer `GET /metrics` avec `export_metrics()`,
  * enregistrer chaque appel `/predict` avec `PredictionTimer()`, `record_prediction(...)` et `record_api_request(...)`.
