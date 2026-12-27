# Stratégie de Surveillance, Fiabilité & Maintenance — DefectPredict

**Responsable :** Sandra Aifa — *Reliability & Monitoring Lead*
**Alignement :** `docs/data_contract.md` v1.0.1 (Aziz Jlassi) · Plateforme : **GitHub + DVC (sans remote) + MLflow local**

---

## 1. Sources de référence (alignées sur le dépôt officiel)

| Ensemble | Fichier DVC | Lignes | Rôle dans le monitoring |
| :--- | :--- | ---: | :--- |
| **Référence** | `data/processed/X_train.csv` + `y_train.csv` | **1 552** | Distribution de référence (80 %, stratifié, `random_state=42`) |
| **Test stable** | `data/processed/X_test.csv` + `y_test.csv` | **389** | Vérification de base : **aucun drift réel attendu** |
| **Drift simulé** | `data/processed/current_data_drifted.csv` | **389** | Validation des alertes (dérive réaliste respectant les 47 règles physiques) |
| **Index commun** | `data/processed/split_index.csv` | **1 941** | Traçabilité `row_id` → `train` / `test` |

### Points d'attention issus du rapport qualité d'Aziz (`reports/data_quality_report.md`)
* **2 lignes incohérentes connues dans le train** (`row_id` **518** et **591**, classe `K_Scatch`) : conservées et signalées — aucune dans le test.
* **Déséquilibre important (rapport × 12)** : `Other_Faults` (673) vs `Dirtiness` (**11** en test) et `Stains` (**14** en test). Une seule erreur sur ces classes rares fait varier leur rappel de **7 à 9 points** !
* **9 variables redondantes** (ex. `LogOfAreas = log10(Pixels_Areas)`, `TypeOfSteel_A400 = 1 - TypeOfSteel_A300`) : un drift réel sur une mesure brute apparaît donc aussi sur sa dérivée.
* **47 règles physiques (`src/data/schema.py`)** : surveillées automatiquement par `src/monitoring/quality_check.py` pour distinguer une **panne capteur / donnée invalide** d'un **Data Drift** statistique.

---

## 2. Indicateurs surveillés (KPI) et seuils d'alerte

| Catégorie | Métrique | Source | Seuil Warning | Seuil Critical | Objectif cible |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Qualité données** | Violations schéma (47 règles + NaN) | `quality_check.py` / `schema.py` | — | `> 0` violation | `0` |
| **Data Drift** | Part des features en dérive | Evidently AI (`DataDriftPreset`) | `≥ 25 %` | `≥ 50 %` | `< 25 %` |
| **Performance ML** | Accuracy globale | Évaluation / MLflow local | `< 0.90` | `< 0.85` | `≥ 0.90` |
| **Performance ML** | **Macro Recall** *(prioritaire)* | Évaluation / MLflow local | `< 0.85` | `< 0.80` | `≥ 0.85` (cible métier 0.90) |
| **Performance ML** | Macro F1-score | Évaluation / MLflow local | `< 0.85` | `< 0.80` | `≥ 0.85` (cible métier 0.90) |
| **Système / API** | Latence de prédiction (p95) | Prometheus (`Histogram`) | `> 2.0 s` | `> 5.0 s` | `≤ 2.0 s` |
| **Système / API** | Taux d'erreur `/predict` | Prometheus (`Counter`) | `> 2 %` | `> 5 %` | `< 1 %` |
| **Système / API** | Disponibilité de l'API | Prometheus (`up`) | — | `up == 0` (> 1 min) | `≥ 99 %` |

---

## 3. Architecture de surveillance

```text
[dvc repro (Aziz) → X_train.csv (1 552) + X_test.csv (389)] + [Nouvelles données prod]
                                        │
                                        ▼
         ┌──────────────────────────────────────────────┐
         │  quality_check.py (47 règles schema.py)      │
         │  drift_detector.py (Evidently AI)            │
         │  alert_checker.py (OK / WARNING / CRITICAL)  │
         │  dashboard_generator.py (HTML interactif)    │
         └──────────────────────────────────────────────┘
                                        │
                                        ▼
[API FastAPI (Roudaina)] ──► /metrics ──► [Prometheus :9090] ──► [Grafana :3000]
                                                   │
                                                   ▼
                                     [7 règles alerts.yml]
```

---

## 4. Plan de réponse & procédure de réentraînement

1. **`OK`** : aucune alerte, 0 violation de schéma, drift `< 25 %` → surveillance passive continue.
2. **`WARNING`** : drift `≥ 25 %`, Recall/F1 `< 0.85` ou latence p95 `> 2 s` → ouvrir `defectpredict_dashboard.html` et `drift_simulated.html`, identifier les features touchées (et leurs couples redondants).
3. **`CRITICAL` / violation schéma** :
   * **Sandra (Monitoring)** : émet l'alerte et documente les features / règles en cause.
   * **Aziz (Data & Pipeline)** : met à jour `params.yaml` / `src/data/`, relance `dvc repro` et committe le nouveau `dvc.lock` sur GitHub.
   * **Hadil (ML & Tracking)** : réentraîne et compare les modèles dans **MLflow local** (avec hash Git + MD5 de `X_train.csv`).
   * **Roudaina (Serving & CI/CD)** : redéploie la nouvelle image Docker FastAPI via GitHub Actions (ou rollback si régression).
   * **Sandra (Monitoring)** : met à jour la référence (`X_train.csv`) et confirme le retour au statut `OK`.

---

## 5. État actuel d'intégration (au 27/12/2026)

| Partie | État dans `azizz598/DefectPredict` | Branchement côté Sandra |
| :--- | :---: | :--- |
| **Aziz (Data & Pipeline)** | ✅ Complet sur `main` (`docs/data_contract.md` v1.0.1) | **Aligné à 100 %** (`config.py`, `quality_check.py`, `simulate_drift.py`) |
| **Hadil (ML & MLflow)** | ⏳ Pas encore fusionné sur `main` | Prêt (`update_model_performance(...)` + `alert_checker.py`) |
| **Roudaina (FastAPI, Docker, CI/CD)** | ⏳ Pas encore fusionné sur `main` | Prêt (`metrics.py` + `prometheus.yml` + `alerts.yml` + Grafana) |
