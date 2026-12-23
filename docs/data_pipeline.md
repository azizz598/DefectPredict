# Pipeline de données – DefectPredict

Responsable : Aziz Jlassi (Data & Pipeline). Ce document grandit à chaque étape.

| Étape | Script | Entrée | Sortie |
|---|---|---|---|
| Téléchargement | `src/data/download.py` | UCI | `data/raw/*` + `manifest.json` |
| Exploration | `src/data/explore.py` | `data/raw/` | `reports/eda_summary.json`, figures |
| **Stage 2 – Préparation** | `src/data/prepare.py` (+ `target.py`, `clean.py`, `schema.py`) | `data/raw/` + `params.yaml` | `data/processed/dataset.csv`, `reports/target_report.json`, `reports/preparation_report.json` |
| **Stage 3 – Split** | `src/data/split.py` | `data/processed/dataset.csv` + `params.yaml` | `X_train/X_test/y_train/y_test.csv`, `split_index.csv`, `reports/split_report.json` |
| Recette de préprocesseur | `src/data/preprocessing.py` | — | `ColumnTransformer` non ajusté (à ajuster sur le train) |

---

## Construction de la variable cible `Fault_Type` (étape 3)

### Pourquoi
Le fichier UCI représente le défaut avec **7 colonnes binaires** (encodage one-hot) :
`Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults`.
Un modèle de classification multi-classe attend **une seule colonne cible**. On remplace donc ces 7 colonnes par une colonne `Fault_Type` qui contient le nom du défaut.

### Contrôles effectués AVANT la transformation (`src/data/target.py`)
1. Les 7 colonnes existent avec leur **nom exact**. L'orthographe officielle est `K_Scatch`, sans « r ».
2. Elles ne contiennent que **0 ou 1**, sans valeur manquante.
3. Chaque ligne a **exactement un 1**.
   - Une ligne avec 0 label ou avec 2 labels ou plus est dite **ambiguë**.
   - Le comportement est fixé par `params.yaml → target.ambiguous_policy` :
     - `error` (valeur par défaut) : le pipeline s'arrête. Aucune donnée n'est supprimée en silence.
     - `drop` : la ligne est retirée **et** son index est écrit dans `reports/target_report.json`.

### Transformation
- `Fault_Type` est le nom de la colonne qui vaut 1 (`idxmax` sur les 7 colonnes).
- Le type est `Categorical`, avec les catégories dans l'ordre d'origine du fichier.
- Les 7 colonnes binaires sont **supprimées** du jeu de variables.
- On travaille sur une **copie** : `data/raw/` n'est jamais modifié. Son empreinte SHA-256 est identique avant et après exécution.

### Contrôles APRÈS la transformation
- Aucune colonne de classe ne reste dans les variables (garde-fou anti-fuite).
- Chaque ligne conservée a une catégorie.
- L'ordre des 27 variables est identique à l'original, et `Fault_Type` est en dernière position.
- **Vérification aller-retour** : on reconstruit les 7 colonnes 0/1 à partir de `Fault_Type` et on les compare à l'original. Le résultat doit être 0 écart.

### Résultats (exécution du 2026-12-20)

| Mesure | Valeur |
|---|---|
| Lignes en entrée / en sortie | 1 941 / 1 941 |
| Lignes avec 0 label | 0 |
| Lignes avec 2 labels ou plus | 0 |
| Lignes supprimées | 0 |
| Écarts à la vérification aller-retour | 0 |
| Dimensions de `dataset.csv` | 1 941 × 28 (27 variables + `Fault_Type`) |

| Fault_Type | Effectif | % |
|---|---:|---:|
| Other_Faults | 673 | 34,67 |
| Bumps | 402 | 20,71 |
| K_Scatch | 391 | 20,14 |
| Z_Scratch | 190 | 9,79 |
| Pastry | 158 | 8,14 |
| Stains | 72 | 3,71 |
| Dirtiness | 55 | 2,83 |

### Fuite de données (data leakage) – pourquoi supprimer les 7 colonnes
Si une colonne comme `Bumps` restait parmi les variables, le modèle « lirait la réponse » : il obtiendrait 100 % en test sans rien apprendre des mesures physiques. Il serait alors inutilisable en production, où ces colonnes n'existent pas. `Fault_Type` est la **seule** information sur le défaut qui reste dans le fichier, et elle sert uniquement de cible `y`.

### Tests
`tests/test_target.py` contient 8 tests, qui passent tous :
- construction correcte ;
- original non modifié ;
- lignes à 0 label et à 2 labels refusées ;
- politique `drop` journalisée ;
- colonne absente ;
- valeur non binaire ;
- dataset réel (1 941 × 28, 0 ligne ambiguë).

```powershell
python -m pytest -q
```

---

## Nettoyage et préparation (étape 4)

### Principe : ne rien apprendre avant le split
`prepare.py` applique uniquement des opérations **qui ne calculent aucune statistique sur les données** : contrôles, typage, suppression de lignes invalides. Tout ce qui s'apprend vit dans `src/data/preprocessing.py` et doit être ajusté avec `fit(X_train)` seulement. C'est le cas de la médiane pour l'imputation, et de la moyenne et de l'écart-type pour la standardisation. Si on standardisait avant le split, la moyenne inclurait les lignes de test : le modèle aurait « vu » le test, et le score serait trop optimiste.

### Opérations et décisions (paramètres : `params.yaml → cleaning`)

| # | Opération | Politique | Résultat sur les vraies données |
|---|---|---|---|
| 1 | Typage forcé (14 entiers, 13 réels) | erreur si non numérique | aucun type modifié |
| 2 | Valeurs manquantes | `keep` : pas d'imputation ici, elle est faite par le préprocesseur sur le train | 0 |
| 3 | Doublons exacts (27 variables + cible) | `drop_exact` | 0 |
| 4 | Doublons conflictuels (mêmes variables, cible différente) | `error` : jamais d'arbitrage automatique | 0 |
| 5 | Règles physiques du schéma (47 règles) | `error` | 0 violation |
| 6 | Outliers IQR × 1,5 | `keep` : mesurés, jamais modifiés | 824 lignes concernées, conservées |
| 7 | Retrait de variables | `drop_features: []` | aucune variable retirée |
| 8 | Encodage catégoriel | non nécessaire : toutes les variables sont numériques, et le type d'acier est déjà en 0/1 | — |

**Bilan** : 1 941 lignes en entrée, 1 941 en sortie, 0 ligne retirée. `dataset.csv` est identique, octet par octet, à celui de l'étape 3, et deux exécutions successives produisent le même fichier.

### Règles du schéma (`src/data/schema.py`)
Elles découlent de la définition des variables. Ce ne sont pas des seuils statistiques.
- Coordonnées et comptages ≥ 0 ; aires et périmètres ≥ 1.
- `Minimum_of_Luminosity` et `Maximum_of_Luminosity` dans [0, 255] (niveaux de gris 8 bits).
- Indices normalisés dans [0, 1] : `Edges_Index`, `Empty_Index`, `Square_Index`, `Outside_X_Index`, `Edges_X_Index`, `Edges_Y_Index`, `Outside_Global_Index`, `SigmoidOfAreas`.
- `Orientation_Index` et `Luminosity_Index` dans [−1, 1] ; variables log ≥ 0.
- Les 14 premières variables sont entières ; `TypeOfSteel_A300` et `TypeOfSteel_A400` valent 0 ou 1, et leur somme vaut exactement 1.
- `X_Minimum ≤ X_Maximum`, `Y_Minimum ≤ Y_Maximum`, luminosité min ≤ max.

### Pourquoi garder les outliers
Sur `Pixels_Areas`, 326 des 395 valeurs hautes appartiennent à **K_Scatch**, dont l'aire médiane vaut 6 281 contre 16,5 à 209 pour les autres classes. Ces valeurs extrêmes sont le **signal** qui caractérise cette classe. Les supprimer ferait disparaître une grande partie des K_Scatch et fausserait le modèle. Le dataset fournit déjà des versions log (`LogOfAreas`, `Log_X_Index`, `Log_Y_Index`).

### Recette du préprocesseur (`src/data/preprocessing.py`)
`build_preprocessor_from_params()` renvoie un `ColumnTransformer` **non ajusté** :

| Groupe | Variables | Étapes |
|---|---|---|
| `log_num` | Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity (skewness > 7) | médiane → log1p → StandardScaler |
| `num` | 21 autres variables continues | médiane → StandardScaler |
| `bin` | TypeOfSteel_A300, TypeOfSteel_A400 | valeur la plus fréquente (pas de scaling) |

Utilisation prévue côté ML, au choix de Hadil :
```python
from sklearn.pipeline import Pipeline
from src.data.preprocessing import build_preprocessor_from_params
pipe = Pipeline([("prep", build_preprocessor_from_params()), ("model", ...)])
pipe.fit(X_train, y_train)
```
Un test vérifie que les moyennes du scaler sont celles du **train** et non celles du dataset complet.

### Tests
16 tests au total, tous réussis : `tests/test_target.py` (8) et `tests/test_cleaning.py` (8).

---

## Séparation Train / Test (étape 5)

### Pourquoi séparer
Le **test** joue le rôle de données « jamais vues ». Il sert uniquement à mesurer la performance finale du modèle. Tout ce qui s'apprend (modèle, imputation, standardisation) s'ajuste sur le **train** seul, sinon le score obtenu sur le test serait trop optimiste.

### Paramètres (`params.yaml → split`)

| Paramètre | Valeur | Rôle |
|---|---|---|
| `test_size` | 0.2 | 80 % train / 20 % test |
| `random_state` | 42 | graine fixe : le découpage est le même à chaque exécution |
| `stratify` | true | même proportion de chaque `Fault_Type` dans train et test |

La stratification est indispensable ici, à cause des classes rares : sans elle, Dirtiness (55 lignes) pourrait n'avoir que 5 exemples en test, ou au contraire 20.

### Résultats (exécution du 2026-12-20)

**Train : 1 552 lignes, Test : 389 lignes, 27 variables.**

| Classe | Total | Train | Test | % Train | % Test |
|---|---:|---:|---:|---:|---:|
| Pastry | 158 | 126 | 32 | 8,12 | 8,23 |
| Z_Scratch | 190 | 152 | 38 | 9,79 | 9,77 |
| K_Scatch | 391 | 313 | 78 | 20,17 | 20,05 |
| Stains | 72 | 58 | 14 | 3,74 | 3,60 |
| Dirtiness | 55 | 44 | 11 | 2,84 | 2,83 |
| Bumps | 402 | 321 | 81 | 20,68 | 20,82 |
| Other_Faults | 673 | 538 | 135 | 34,66 | 34,70 |

L'écart maximal de proportion entre train et test est de **0,14 point**.

### Fichiers produits (`data/processed/`)

| Fichier | Contenu |
|---|---|
| `X_train.csv` / `X_test.csv` | les 27 variables, dans l'ordre de `dataset.csv`, avec en-tête |
| `y_train.csv` / `y_test.csv` | une colonne `Fault_Type` (texte), alignée ligne à ligne avec X |
| `split_index.csv` | `row_id` (numéro de ligne du fichier brut, en commençant à 0) → `train` ou `test` |

`split_index.csv` permet de retrouver l'origine de chaque observation. Il permet aussi à Sandra, pour le drift, de comparer exactement les mêmes ensembles.

### Contrôles automatiques
- Aucune ligne n'est à la fois dans train et test, et aucune ligne n'est perdue.
- L'ordre des variables est identique dans `X_train`, `X_test` et `dataset.csv`.
- X et y sont alignés.
- Deux exécutions produisent des fichiers identiques (vérifié par SHA-256).

### Tests
`tests/test_split.py` contient 4 tests : tailles et absence de chevauchement, ordre des variables sans la cible, stratification (au plus 1 ligne d'écart par classe), et reproductibilité selon la graine. **20 tests au total, tous réussis.**

### Chargement côté ML
```python
import pandas as pd
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv")["Fault_Type"]
X_test  = pd.read_csv("data/processed/X_test.csv")
y_test  = pd.read_csv("data/processed/y_test.csv")["Fault_Type"]
```

---

## Pipeline DVC (étape 6)

### Choix d'architecture : option B, pas de remote
L'équipe a choisi **GitHub pour le code et MLflow en local**, sans DagsHub. Le dataset est public et petit (300 Ko) : **la source des données est UCI elle-même**. Le premier stage le télécharge et vérifie chaque fichier contre une empreinte SHA-256 figée dans `params.yaml`. Si UCI modifiait le fichier, le pipeline s'arrêterait au lieu de continuer silencieusement avec d'autres données.

Il n'y a donc **pas de `dvc push` / `dvc pull`**. Un coéquipier reconstruit tout avec `dvc repro`, et `dvc.lock` (versionné dans Git) prouve qu'il obtient exactement les mêmes fichiers.

### Les concepts en bref
- **DVC (Data Version Control)** : un « Git pour les données ». Git versionne le code. DVC calcule un **hash** de chaque fichier de données et l'écrit dans `dvc.lock`. Les fichiers eux-mêmes restent hors de Git.
- **Versionnement des données** : chaque commit Git contient un `dvc.lock`, c'est-à-dire la liste exacte des hash des données produites par ce code. Revenir à un ancien commit permet de savoir exactement quelles données étaient utilisées.
- **Pipeline DVC** : `dvc.yaml` décrit les étapes, avec pour chacune sa commande, ses dépendances, ses paramètres et ses sorties. DVC en déduit l'ordre d'exécution et **ne relance que ce qui a changé**.
- **Reproductibilité** : mêmes données, même code et mêmes paramètres donnent les mêmes résultats, à l'octet près.

### Graphe (`dvc dag`)
```
download ──► validate ──► prepare ──► split
    └────────────────────────▲
```
`prepare` dépend à la fois des fichiers bruts et du rapport de validation. Il ne peut donc s'exécuter qu'après une validation réussie.

| Stage | Commande | Dépendances principales | Paramètres | Sorties |
|---|---|---|---|---|
| `download` | `python src/data/download.py` | download.py | `download` (url, sha256) | `data/raw/*` (zip, Faults.NNA, Faults27x7_var, manifest.json) |
| `validate` | `python src/data/validate.py` | validate.py, schema.py, fichiers bruts | `download.sha256`, `validation`, `target.class_columns` | `reports/validation_report.json` (métrique) |
| `prepare` | `python src/data/prepare.py` | prepare/target/clean/schema.py, fichiers bruts, rapport de validation | `target`, `cleaning` | `data/processed/dataset.csv`, rapports cible et préparation |
| `split` | `python src/data/split.py` | split.py, dataset.csv | `split`, `target.name`, `target.class_columns` | `X_train/X_test/y_train/y_test.csv`, `split_index.csv`, `reports/split_report.json` (métrique) |

### Stage 1 – Validation (`src/data/validate.py`)
Il exécute 15 contrôles **avant toute transformation** :
- présence et SHA-256 des 3 fichiers ;
- nombre de colonnes (34) et noms identiques au schéma ;
- nombre de lignes (1 941) et 34 champs par ligne ;
- colonnes toutes numériques et aucune valeur manquante ;
- classes binaires, avec exactement un label par ligne ;
- règles physiques du schéma.

Si un contrôle échoue, le script se termine avec le code 1 et `dvc repro` s'arrête. Résultat actuel : **15/15**.

### Ce qui va dans Git et ce qui n'y va pas

| Dans Git | Hors de Git (cache DVC `.dvc/cache`) |
|---|---|
| code `src/`, `tests/`, `dvc.yaml`, **`dvc.lock`**, `params.yaml`, `.dvc/config`, `.dvcignore`, rapports JSON, docs | `data/raw/*`, `data/processed/*` |

Vérifié avec `git add -n .` : aucun fichier de données n'est proposé à Git.

### Commandes

| Besoin | Commande |
|---|---|
| Exécuter / mettre à jour le pipeline | `dvc repro` |
| Voir ce qui a changé | `dvc status` |
| Voir le graphe | `dvc dag` |
| Voir les métriques | `dvc metrics show` |
| Tout recalculer (sans cache) | `dvc repro --force --no-run-cache` |
| Comparer les paramètres / métriques avec le dernier commit | `dvc params diff`, `dvc metrics diff` |

### Preuve de reproductibilité (2026-12-20)
1. `dvc repro`, puis `dvc status` affiche « Data and pipelines are up to date ».
2. Un second `dvc repro` ignore les 4 stages (« didn't change, skipping »).
3. On supprime toutes les données et tous les rapports, puis on lance `dvc repro --force --no-run-cache`. Les 4 stages s'exécutent et **`dvc.lock` est identique octet par octet** à celui de la première exécution.

### Récupérer les données (coéquipiers)
```powershell
git clone <url-github>/DefectPredict.git
cd DefectPredict
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
dvc repro          # télécharge depuis UCI, valide, prépare, sépare
dvc status         # doit afficher : Data and pipelines are up to date.
```
Si `dvc status` signale une différence juste après `dvc repro`, c'est que vos données ne correspondent pas à celles du commit. Prévenez Aziz.

### Créer une nouvelle version des données
1. Modifier un paramètre (par exemple `split.random_state` dans `params.yaml`) ou un script.
2. Lancer `dvc repro` : seuls les stages concernés sont relancés.
3. Contrôler avec `dvc params diff` et `dvc metrics diff`.
4. Committer `params.yaml`, `dvc.lock`, les rapports et le code dans **le même commit**. Ce commit **est** la nouvelle version des données.
5. Prévenir l'équipe : tout changement de colonnes, de cible ou de split doit être annoncé, conformément au contrat de données.

### Problème rencontré
`pathspec` 1.x, installé automatiquement comme dépendance de DVC, provoque une erreur `cannot import name '_DIR_MARK'` au lancement de DVC. Correctif : `pathspec==0.12.1` est figé dans `requirements.txt`.
