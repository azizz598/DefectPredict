# Contrat de données – DefectPredict

**Version** : 1.0.1 (2026-12-27)
**Producteur** : Aziz Jlassi (Data & Pipeline)
**Consommateurs** : Hadil Mansour (ML), Roudaina Mdoukhi (API), Sandra Aifa (monitoring)

Ce document fixe ce que les autres parties du projet peuvent considérer comme stable.
`tests/test_contract.py` vérifie automatiquement que les fichiers le respectent.

## 1. Fichiers fournis (`data/processed/`, après `dvc repro`)

Format : CSV, séparateur virgule, décimales avec un point, UTF-8, avec en-tête, sans colonne d'index.

| Fichier | Lignes | Colonnes | MD5 (`dvc.lock`) |
|---|---:|---:|---|
| `dataset.csv` | 1 941 | 28 (27 variables + cible) | `4f58120926b33c448b756d1c670af249` |
| `X_train.csv` | 1 552 | 27 | `a80cf27b2551e32d7f801e997cd821dc` |
| `X_test.csv` | 389 | 27 | `bbe62c63576766d9fda97a38ab0d28cc` |
| `y_train.csv` | 1 552 | 1 | `9d5b4d2125668b48ab3a4ad7c9235274` |
| `y_test.csv` | 389 | 1 | `8a93c1a2a25c8776fb615c9003707950` |
| `split_index.csv` | 1 941 | 2 (`row_id`, `set`) | `ede2269f08bb03cd34c532e38f89b6bb` |

- La ligne *n* de `X_train.csv` correspond à la ligne *n* de `y_train.csv` (idem pour le test).
- Split : 80/20, stratifié, `random_state=42`.

## 2. Variable cible

Nom exact : **`Fault_Type`**. Texte, 7 valeurs, jamais vide, sensible à la casse.

| Valeur | Total | Train | Test | % du total |
|---|---:|---:|---:|---:|
| `Pastry` | 158 | 126 | 32 | 8,14 |
| `Z_Scratch` | 190 | 152 | 38 | 9,79 |
| `K_Scatch` | 391 | 313 | 78 | 20,14 |
| `Stains` | 72 | 58 | 14 | 3,71 |
| `Dirtiness` | 55 | 44 | 11 | 2,83 |
| `Bumps` | 402 | 321 | 81 | 20,71 |
| `Other_Faults` | 673 | 538 | 135 | 34,67 |

> `K_Scatch` s'écrit **sans « r »**, comme dans le fichier officiel UCI.

## 3. Variables explicatives (27, dans cet ordre)

« Valeurs permises » est la règle garantie par le pipeline. « Observé » est l'étendue dans les données actuelles.

| # | Nom | Type | Valeurs permises | Observé |
|---:|---|---|---|---|
| 1 | `X_Minimum` | int64 | ≥ 0 | 0 – 1 705 |
| 2 | `X_Maximum` | int64 | ≥ `X_Minimum` | 4 – 1 713 |
| 3 | `Y_Minimum` | int64 | ≥ 0 | 6 712 – ≈ 12,99 M |
| 4 | `Y_Maximum` | int64 | ≥ `Y_Minimum` | 6 724 – ≈ 12,99 M |
| 5 | `Pixels_Areas` | int64 | ≥ 1 | 2 – 152 655 |
| 6 | `X_Perimeter` | int64 | ≥ 1 | 2 – 10 449 |
| 7 | `Y_Perimeter` | int64 | ≥ 1 | 1 – 18 152 |
| 8 | `Sum_of_Luminosity` | int64 | ≥ 0 | 250 – ≈ 11,59 M |
| 9 | `Minimum_of_Luminosity` | int64 | 0 à 255 | 0 – 203 |
| 10 | `Maximum_of_Luminosity` | int64 | 0 à 255, ≥ minimum | 37 – 253 |
| 11 | `Length_of_Conveyer` | int64 | ≥ 1 | 1 227 – 1 794 |
| 12 | `TypeOfSteel_A300` | int64 | 0 ou 1 | 0 – 1 |
| 13 | `TypeOfSteel_A400` | int64 | 0 ou 1, A300 + A400 = 1 | 0 – 1 |
| 14 | `Steel_Plate_Thickness` | int64 | ≥ 1 | 40 – 300 |
| 15 | `Edges_Index` | float64 | 0 à 1 | 0 – 0,9952 |
| 16 | `Empty_Index` | float64 | 0 à 1 | 0 – 0,9439 |
| 17 | `Square_Index` | float64 | 0 à 1 | 0,0083 – 1 |
| 18 | `Outside_X_Index` | float64 | 0 à 1 | 0,0015 – 0,8759 |
| 19 | `Edges_X_Index` | float64 | 0 à 1 | 0,0144 – 1 |
| 20 | `Edges_Y_Index` | float64 | 0 à 1 | 0,0484 – 1 |
| 21 | `Outside_Global_Index` | float64 | 0 à 1 | 0 ; 0,5 ; 1 |
| 22 | `LogOfAreas` | float64 | ≥ 0 | 0,3010 – 5,1837 |
| 23 | `Log_X_Index` | float64 | ≥ 0 | 0,3010 – 3,0741 |
| 24 | `Log_Y_Index` | float64 | ≥ 0 | 0 – 4,2587 |
| 25 | `Orientation_Index` | float64 | −1 à 1 | −0,9910 – 0,9917 |
| 26 | `Luminosity_Index` | float64 | −1 à 1 | −0,9989 – 0,6421 |
| 27 | `SigmoidOfAreas` | float64 | 0 à 1 | 0,1190 – 1 |

## 4. Garanties de qualité

| Point | État |
|---|---|
| Valeurs manquantes | aucune |
| Doublons | aucun |
| Lignes retirées du dataset original | aucune |
| Lignes communes à train et test | aucune |
| Luminosité incohérente | 2 lignes `K_Scatch` du train (`row_id` 518 et 591), conservées : voir `reports/data_quality_report.md` |
| Outliers | conservés (824 lignes concernées, règle IQR × 1,5), car ils caractérisent surtout `K_Scatch` |
| Standardisation, imputation, encodage de la cible | **non appliqués** : les valeurs sont brutes |

## 5. Points d'attention

**Pour Hadil (ML)**
- Ajuster tout préprocesseur sur `X_train` uniquement. Une recette facultative existe : `src/data/preprocessing.py`.
- Classes déséquilibrées (rapport d'environ 12 entre `Other_Faults` et `Dirtiness`) : l'accuracy seule est trompeuse.
- Ne pas choisir le modèle sur le test : utiliser une validation croisée sur le train. Avec 11 `Dirtiness` et 14 `Stains` en test, les scores de ces classes sont peu précis.
- Variables redondantes : A300/A400 (r = −1), `Y_Minimum`/`Y_Maximum` (r ≈ 1), `X_Minimum`/`X_Maximum` (r = 0,99).
- Certains modèles exigent une cible numérique : sauvegarder alors l'encodeur avec le modèle.

**Pour Roudaina (API)** : recevoir les 27 variables avec ces noms, dans cet ordre. Les règles de la section 3 peuvent servir à valider les requêtes (`src/data/schema.py`).

**Pour Sandra (monitoring)** : `X_train.csv` est la référence naturelle pour le drift. `X_test.csv` vient du même tirage : aucun drift réel n'y est attendu.

## 6. Utilisation

```python
import pandas as pd

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv")["Fault_Type"]
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Fault_Type"]
```

## 7. Règles de changement

1. Personne ne modifie à la main les fichiers de `data/`. Tout changement passe par `params.yaml` ou `src/data/`, puis `dvc repro`.
2. Un changement est proposé dans une pull request et annoncé à l'équipe **avant** d'être fusionné.
3. Le même commit contient le code, `params.yaml`, `dvc.lock`, les rapports et ce contrat mis à jour.

| Changement | Version | Conséquence |
|---|---|---|
| Colonne renommée, retirée, déplacée ou de type différent ; classes ou split modifiés | majeure (2.0) | modèles à réentraîner, accord de l'équipe requis |
| Colonne ajoutée à la fin | mineure (1.1) | à annoncer |
| Documentation seulement | correctif (1.0.1) | aucune |

Pour savoir quelles données ont servi à un modèle, noter dans MLflow le hash du commit Git et le MD5 de `X_train.csv`.

## 8. Historique

| Version | Date | Changement |
|---|---|---|
| 1.0 | 2026-12-27 | Première version |
| 1.0.1 | 2026-12-27 | Documentation : 2 lignes à luminosité incohérente signalées. Données inchangées |
