# DefectPredict – Module Machine Learning & Tracking

**Responsable :** Hadil Mansour (Machine Learning & Tracking Lead)  
**Branche de développement :** `feature/ml-tracking`

---

## 1. Vue d'ensemble

Ce module couvre l'exploration orientée ML, le prétraitement reproductible sans fuite de données, la comparaison de modèles multiclasse, l'optimisation, le suivi MLflow et l'export du modèle final prêt pour l'intégration.

Il consomme directement les sorties versionnées par le pipeline DVC d'Aziz Jlassi (`data/processed/X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv` et `params.yaml`).

---

## 2. Constats clés de l'exploration ML (`X_train` uniquement)

- **Schéma réel :** 1 941 observations × 27 variables explicatives (`14 int64`, `13 float64`) + cible `Fault_Type` (7 classes exclusives, 0 manquant, 0 doublon, 0 ambiguïté).
- **Orthographe officielle :** `Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps`, `Other_Faults`.
- **Split stratifié officiel :** 1 552 Train (80 %) / 389 Test (20 %), `random_state=42`, écart max de proportion `0.14` pt.
- **Déséquilibre sévère :** ratio `12.23 : 1` sur le train (`Other_Faults`: 538, `Bumps`: 321, `K_Scatch`: 313, `Z_Scratch`: 152, `Pastry`: 126, `Stains`: 58, `Dirtiness`: 44).
- **Colinéarités détectées (`|r| >= 0.85`) :** 15 paires dont 2 colinéarités parfaites :
  - `Y_Minimum` ↔ `Y_Maximum` (`r = 1.0000`)
  - `TypeOfSteel_A300` ↔ `TypeOfSteel_A400` (`r = -1.0000`)
- **Asymétrie sur `X_train` :** `Outside_X_Index` (`5.26`), `Sum_of_Luminosity` (`3.25`), `Pixels_Areas` (`3.11`), `X_Perimeter` (`2.85`), `Y_Perimeter` (`2.81`).

---

## 3. Prétraitement & stratégie de validation

- Réutilisation directe de `build_preprocessor_from_params()` (`src/data/preprocessing.py`) à l'intérieur de chaque `sklearn.pipeline.Pipeline`.
- **Prévention du Data Leakage :** médiane, moyenne et écart-type ajustés uniquement sur `X_train` (vérifié : sur Train `max|mean| = 5.56e-16` et `max|std-1| = 2.22e-16` ; sur Test `max|mean| = 0.0880`).
- **Encodage fixe des classes :** ordre officiel de `params.yaml` (`0..6`).
- **Validation croisée :** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`Dirtiness` : 8 à 9 exemples par fold).

---

## 4. Résultats expérimentaux

### 4.1 Modèles de base (`src/models/train_baselines.py`)

| Modèle | CV Macro F1 (moy ± std) | CV Train F1 | Test Acc | Test Macro F1 | Test Macro Recall / Bal Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `XGBoost_Default` | **0.8139 ± 0.0230** | 1.0000 | 0.8021 | **0.8258** | **0.7998** |
| `RandomForest_Balanced` | 0.7981 ± 0.0316 | 1.0000 | 0.8046 | 0.8226 | 0.7864 |
| `RandomForest_Default` | 0.7913 ± 0.0273 | 1.0000 | **0.8072** | 0.8143 | 0.7957 |
| `ExtraTrees_Balanced` | 0.7780 ± 0.0286 | 1.0000 | 0.7918 | 0.8150 | 0.7938 |
| `DecisionTree_Balanced` | 0.6998 ± 0.0293 | 0.8364 | 0.6941 | 0.6977 | 0.7267 |
| `LogisticRegression_Balanced` | 0.6678 ± 0.0116 | 0.6921 | 0.6555 | 0.6524 | 0.7456 |
| `Dummy_MostFrequent` | 0.0735 ± 0.0002 | 0.0735 | 0.3470 | 0.0736 | 0.1429 |

*Analyse des erreurs (`XGBoost_Default`, n=389) :* 64 des 77 erreurs (83 %) se concentrent dans le trio `{Pastry, Bumps, Other_Faults}` (`Pastry` F1 = `0.563`), tandis que `Z_Scratch` (`0.959`), `K_Scatch` (`0.954`), `Stains` (`0.923`) et `Dirtiness` (`0.900`) sont très bien reconnus.

### 4.2 Optimisation & Feature Engineering (`src/models/tune_and_compare.py`)

Principaux résultats (CV 5-fold stratifiée, poids calculés par fold) :

| Candidat | CV Macro F1 (moy ± std) | Overfit gap | Test Acc | Test Macro F1 | Test Macro Recall / Bal Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `XGB_Default_Domain35_Unweighted` | **0.8228 ± 0.0204** | 0.1772 | 0.7969 | 0.8179 | 0.7982 |
| `XGB_Reg_Domain35_Unweighted` | 0.8209 ± 0.0217 | 0.1771 | 0.7918 | 0.8192 | 0.7941 |
| **`XGB_Reg_27_SqrtBalanced`** *(retenu)* | **0.8172 ± 0.0228** | 0.1773 | **0.7995** | **0.8266** | **0.8251** |
| `HistGB_Domain35_Balanced` | 0.8156 ± 0.0184 | 0.1844 | 0.7969 | 0.8155 | 0.8106 |
| `XGB_Reg_27_FullBalanced` | 0.8039 ± 0.0164 | 0.1764 | 0.7738 | 0.8069 | 0.8194 |
| `ExtraTrees_Tuned_Domain35_Balanced` | 0.8014 ± 0.0098 | 0.1951 | 0.7841 | 0.8047 | 0.8125 |
| `RF_Tuned_27_Balanced` | 0.7910 ± 0.0193 | 0.2008 | 0.7943 | 0.8113 | 0.7965 |
| `SVC_RBF_27_Balanced` | 0.7681 ± 0.0092 | 0.0684 | 0.7301 | 0.7616 | 0.8086 |

---

## 5. Modèle final retenu & justification

**Modèle retenu :** `XGB_Reg_27_SqrtBalanced` (`DefectPredict_BestModel` v1 dans MLflow Model Registry, `run_id=26756447a5fb43d78f29830fdb9ae753`).

- En validation croisée 5-fold, `XGB_Default_Domain35_Unweighted` (`0.8228`) et `XGB_Reg_27_SqrtBalanced` (`0.8172`) sont statistiquement équivalents (écart `0.0056 < std ~0.020`).
- `XGB_Reg_27_SqrtBalanced` obtient le meilleur **Macro F1 (`0.8266`)** et le meilleur **Macro Recall / Balanced Accuracy (`0.8251`)** sur le jeu de test (`Accuracy = 0.7995`).
- Il produit un pipeline **100 % autonome** sur les 27 variables standard (`custom_code_required_for_loading: false`), ce qui simplifie et sécurise le déploiement FastAPI/Docker.

### Bilan honnête face aux objectifs indicatifs
Les objectifs initiaux (`Accuracy >= 0.90`, `Macro F1/Recall/BalAcc >= 0.85`) ne sont pas atteints globalement en raison du chevauchement intrinsèque entre `Pastry`, `Bumps` et la classe hétérogène `Other_Faults` (comportement classique connu sur *UCI Steel Plates Faults*).

---

## 6. Tracking MLflow (portable local ↔ DagsHub)

- **Version :** MLflow `2.22.5` (avec `sqlalchemy>=2.0.0,<2.1.0` pour compatibilité `FallbackAsyncAdaptedQueuePool`).
- **Expérience :** `DefectPredict` (10 runs enregistrés avec hyperparamètres, métriques CV/Test, temps d'entraînement, empreinte `dvc.lock`, matrices de confusion PNG, rapports JSON, signatures et modèles).
- **Mode actuel :** SQLite local (`sqlite:///mlruns/mlflow.db`, hors Git).
- **Note DagsHub :** les inscriptions de nouveaux comptes DagsHub étant fermées lors du développement (*"Registration is closed"*), la configuration passe par `.env` (`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`). Basculer vers DagsHub ou un serveur MLflow hébergé ne demande aucune modification de code.
- **Export versionné dans Git :** `reports/ml/mlflow_runs_summary.csv`.

---

## 7. Contrats d'intégration pour l'équipe

- **Aziz Jlassi (Data & DVC) :** consommation directe des CSV et de `build_preprocessor_from_params()` depuis `params.yaml`.
- **Roudaina Mdoukhi (Serving & CI/CD) :**
  - `models/best_model/model.joblib` (`4.14 Mo`, aucune dépendance `src/` custom)
  - `models/best_model/metadata.json` (ordre exact des 27 colonnes, types, `class_order`, versions Python/`scikit-learn 1.5.2`/`xgboost 2.1.4`)
  - `models/best_model/sample_io.json` (exemple réel d'entrée/sortie JSON pour `/predict`)
- **Sandra Aifa (Monitoring & Drift) :**
  - `models/best_model/monitoring_reference.json` (statistiques de référence sur `X_train`, métriques baseline et distribution prédite sur `X_test`)

---

## 8. Commandes de reproduction

```powershell
# Installation des dependances ML (apres requirements.txt)
pip install -r requirements-ml.txt

# Donnees (pipeline DVC d'Aziz)
dvc repro

# Exploration ML, baselines, tuning, tracking MLflow, export final
python -m src.models.eda_ml
python -m src.models.verify_step3
python -m src.models.train_baselines
python -m src.models.tune_and_compare
python -m src.models.run_mlflow_experiments
python -m src.models.export_best_model

# Interface web MLflow
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000

# Tests automatises (Data + ML)
python -m pytest -q
```