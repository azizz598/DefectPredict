# Rapport d'exploration des données – Steel Plates Faults

**Projet** : DefectPredict · **Partie** : Data & Pipeline · **Responsable** : Aziz Jlassi
**Date** : 2026-12-20 · **Script** : `src/data/explore.py` · **Notebook** : `notebooks/01_data_exploration.ipynb`

Tous les chiffres ci-dessous sont calculés par `src/data/explore.py` (voir `reports/eda_summary.json`).

---

## 1. Source et intégrité

| Élément | Valeur |
|---|---|
| Source | https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip |
| Fichiers extraits | `Faults.NNA` (données), `Faults27x7_var` (noms des colonnes) |
| SHA-256 `Faults.NNA` | `08994f5b0185a8e6cc22afe9910fd36834990fb1ca30852ed79012a832fbff55` |
| SHA-256 `Faults27x7_var` | `887dbfa140b48877b706865ef277550dc0203699243c600e24bfe8b090a9a953` |
| Traçabilité | `data/raw/manifest.json` |

**Format réel** : `Faults.NNA` est un fichier texte séparé par **tabulations**, **sans ligne d'en-tête**, avec des fins de ligne Windows (CRLF). Les 34 noms de colonnes sont fournis à part, un par ligne, dans `Faults27x7_var`.

## 2. Structure

- **1 941 observations × 34 colonnes** : ce sont bien les chiffres annoncés.
- **27 variables explicatives** + **7 colonnes de classes binaires**.
- Types : 14 variables entières (`int64`), 13 réelles (`float64`), les 7 classes en `int64` (0/1).
- Aucune variable textuelle, donc aucun encodage catégoriel n'est nécessaire.

**Variables explicatives (ordre du fichier)** :
`X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity, Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index, Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas, Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas`

**Colonnes de classes** : `Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults`

> ⚠️ La colonne s'appelle **`K_Scatch`** (sans « r ») dans le fichier officiel. On garde cette orthographe pour ne pas casser la correspondance avec la source.

## 3. Qualité des données

| Contrôle | Résultat |
|---|---|
| Valeurs manquantes | **0** (aucune colonne concernée) |
| Doublons (lignes complètes) | **0** |
| Doublons (variables seules, labels ignorés) | **0** |
| Variables constantes | aucune |
| `TypeOfSteel_A300 + TypeOfSteel_A400 = 1` | 1 941 / 1 941 lignes |
| `X_Minimum > X_Maximum` | 0 |
| `Y_Minimum > Y_Maximum` | 0 |
| `Minimum_of_Luminosity > Maximum_of_Luminosity` | 0 |
| `Pixels_Areas < 0` | 0 |

**Conclusion** : le dataset est complet et cohérent. Aucune imputation ni déduplication n'est nécessaire.

## 4. Variable cible : analyse avant construction de `Fault_Type`

- Chaque colonne de classe ne contient que les valeurs **{0, 1}**.
- Nombre de labels par ligne : **0 label → 0 ligne**, **1 label → 1 941 lignes**, **2 labels ou plus → 0 ligne**.
- Il n'y a donc **aucune observation ambiguë** : `Fault_Type` peut être construite sans supprimer de ligne (étape 3).

| Classe | Effectif | % |
|---|---:|---:|
| Other_Faults | 673 | 34,67 |
| Bumps | 402 | 20,71 |
| K_Scatch | 391 | 20,14 |
| Z_Scratch | 190 | 9,79 |
| Pastry | 158 | 8,14 |
| Stains | 72 | 3,71 |
| Dirtiness | 55 | 2,83 |

**Déséquilibre** : la classe majoritaire (Other_Faults) est environ **12 fois** plus fréquente que la minoritaire (Dirtiness). Conséquences :
- le split devra être **stratifié** (étape 5) ;
- l'information est à transmettre à Hadil : utiliser des métriques adaptées (F1 macro, matrice de confusion) et éventuellement `class_weight`. Le choix lui revient.

Figure : `reports/figures/class_distribution.png`

## 5. Distributions

- **Très asymétriques** (|skewness| > 2) : `Y_Perimeter` (39,3), `X_Perimeter` (21,5), `Pixels_Areas` (14,1), `Sum_of_Luminosity` (7,7), `Outside_X_Index` (5,2), `Y_Minimum`/`Y_Maximum` (2,8), `Steel_Plate_Thickness` (2,2).
- Exemple : `Pixels_Areas` a une médiane de 174, un 3ᵉ quartile de 822 et un maximum de 152 655.
- Le dataset contient **déjà** des versions log de ces variables (`LogOfAreas`, `Log_X_Index`, `Log_Y_Index`, `SigmoidOfAreas`).
- `Steel_Plate_Thickness` prend seulement 24 valeurs distinctes (de 40 à 300). `Length_of_Conveyer` en prend 84 (de 1 227 à 1 794).
- `TypeOfSteel_A300` / `TypeOfSteel_A400` sont les deux seules variables binaires. Elles forment un encodage one-hot déjà fait.

Figures : `histograms.png`, `boxplots_zscore.png`, `steel_type_by_class.png`

## 6. Valeurs aberrantes (règle IQR × 1,5)

| Variable | Nb outliers | % | Skewness |
|---|---:|---:|---:|
| Sum_of_Luminosity | 399 | 20,56 | 7,73 |
| Pixels_Areas | 395 | 20,35 | 14,08 |
| Outside_X_Index | 370 | 19,06 | 5,18 |
| X_Perimeter | 352 | 18,13 | 21,54 |
| Steel_Plate_Thickness | 240 | 12,36 | 2,21 |
| Y_Perimeter | 179 | 9,22 | 39,29 |
| Maximum_of_Luminosity | 146 | 7,52 | 1,29 |
| Luminosity_Index | 134 | 6,90 | 0,68 |

**824 lignes sur 1 941 (42 %)** ont au moins une valeur hors des bornes IQR. La table complète est dans `reports/outliers_iqr.csv`.

**Interprétation, c'est le point clé** : ces valeurs ne sont pas, dans leur ensemble, des erreurs de mesure (2 lignes incohérentes font exception, voir `data_quality_report.md`). Elles sont **portées par une classe précise** :

| Variable | Outliers venant de K_Scatch | Total outliers (haut) |
|---|---:|---:|
| Pixels_Areas | 326 | 395 |
| Sum_of_Luminosity | 329 | 399 |
| X_Perimeter | 294 | 352 |

Médiane de `Pixels_Areas` par classe : K_Scatch **6 281**, contre 16,5 à 209 pour les autres classes. Les rayures K sont simplement des défauts beaucoup plus grands.

**Décision proposée** : **ne pas supprimer** les outliers, car les retirer effacerait une grande partie de la classe K_Scatch. Si un modèle sensible aux échelles est utilisé, on s'appuiera sur les variables log existantes et/ou une standardisation **apprise sur le train uniquement**. Ce choix sera validé à l'étape 4.

## 7. Corrélations (|r| ≥ 0,9)

| Paire | r |
|---|---:|
| TypeOfSteel_A300 – TypeOfSteel_A400 | −1,000 |
| Y_Minimum – Y_Maximum | 1,000 |
| X_Minimum – X_Maximum | 0,988 |
| Pixels_Areas – Sum_of_Luminosity | 0,979 |
| Pixels_Areas – X_Perimeter | 0,967 |
| X_Perimeter – Sum_of_Luminosity | 0,913 |
| X_Perimeter – Y_Perimeter | 0,912 |

- A300/A400 sont exactement complémentaires (r = −1). L'une des deux est redondante.
- Y_Min/Y_Max sont quasi identiques : les défauts sont petits par rapport à la longueur de la tôle.
- Ces redondances ne gênent pas un modèle à arbres, mais elles comptent pour un modèle linéaire. **On ne supprime aucune colonne à ce stade.** L'information sera transmise à Hadil, qui décidera de la sélection de variables.

Figures : `correlation_matrix.png`, `features_by_class.png`

## 8. Points à décider pour la suite

1. **Étape 3** : construire `Fault_Type` à partir des 7 colonnes (1 label par ligne, aucune perte), puis retirer ces 7 colonnes de X.
2. **Étape 4** : pas d'imputation ni de déduplication (rien à corriger). Outliers conservés. Normalisation éventuelle dans un `Pipeline` scikit-learn appris sur le train.
3. **Étape 5** : split 80/20 **stratifié** avec `random_state` fixe. Les classes Stains (72) et Dirtiness (55) n'auront qu'environ 14 et 11 exemples en test.
4. **À communiquer à Hadil** : déséquilibre des classes, variables redondantes, orthographe `K_Scatch`.
