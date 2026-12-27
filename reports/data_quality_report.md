# Rapport de qualité des données – Steel Plates Faults

**Projet** : DefectPredict · **Responsable** : Aziz Jlassi (Data & Pipeline) · **Date** : 2026-12-27
**Données évaluées** : `data/raw/Faults.NNA` (SHA-256 `08994f5b…fbff55`) et `data/processed/dataset.csv` (MD5 `4f581209…f249`)

## 1. Synthèse

Le dataset est **utilisable pour l'entraînement** : il est complet, sans doublon et bien étiqueté. Aucune ligne n'a été retirée ni modifiée. Trois points sont à connaître : 2 lignes ont une luminosité incohérente, les classes sont déséquilibrées et plusieurs variables sont redondantes.

| Dimension | Question posée | Résultat | État |
|---|---|---|---|
| Intégrité | Est-ce bien le fichier officiel ? | 3 empreintes SHA-256 conformes | ✅ |
| Complétude | Manque-t-il des valeurs ? | 0 valeur manquante | ✅ |
| Unicité | Y a-t-il des doublons ? | 0, même en ignorant la position du défaut | ✅ |
| Validité | Les valeurs sont-elles permises ? | 47 règles, 0 violation | ✅ |
| Étiquetage | Un seul défaut par ligne ? | 1 941 / 1 941 | ✅ |
| Cohérence | Les variables s'accordent-elles entre elles ? | 2 lignes incohérentes (0,1 %) | ⚠️ |
| Équilibre | Les classes sont-elles comparables ? | rapport de 12 entre la plus et la moins fréquente | ⚠️ |
| Redondance | Chaque variable apporte-t-elle une information ? | 9 variables se calculent à partir d'autres | ⚠️ |

## 2. Cohérence entre variables

### Géométrie : cohérente
Les défauts ont tous une largeur et une hauteur non nulles. L'aire ne dépasse jamais celle du rectangle englobant, et `X_Maximum` ne dépasse jamais `Length_of_Conveyer`.

### Luminosité : 2 lignes incohérentes
La luminosité moyenne (`Sum_of_Luminosity / Pixels_Areas`) devrait être comprise entre le minimum et le maximum. Ce n'est pas le cas pour 2 lignes :

| `row_id` | Classe | Ensemble | Aire | Somme | Min – Max | Moyenne calculée |
|---:|---|---|---:|---:|---|---:|
| 518 | K_Scatch | train | 5 357 | 764 | 123 – 134 | **0,14** |
| 591 | K_Scatch | train | 5 993 | 589 956 | 132 – 132 | **98,4** |

Il s'agit probablement d'erreurs dans la source. `Luminosity_Index` est calculé à partir de la même somme, il est donc touché aussi (−0,9989 pour la ligne 518).

**Décision** : lignes **conservées et signalées**. On ne connaît pas la vraie valeur, donc on ne la corrige pas. Elles représentent 2 des 313 K_Scatch du train, et aucune n'est dans le test. Les exclure de l'entraînement reste possible, en accord avec Hadil.

## 3. Valeurs aberrantes

824 lignes (42 %) ont au moins une valeur hors des bornes IQR × 1,5. Pour `Pixels_Areas`, 326 des 395 valeurs concernées appartiennent à `K_Scatch`, dont les défauts sont naturellement grands.

**Décision** : conservées. À part les 2 lignes ci-dessus, rien n'indique des erreurs. Le cas le plus extrême (`row_id` 391 : aire de 152 655, `Y_Perimeter` de 18 152) respecte les contrôles de cohérence.

## 4. Équilibre des classes

| Classe | Effectif | % |
|---|---:|---:|
| Other_Faults | 673 | 34,67 |
| Bumps | 402 | 20,71 |
| K_Scatch | 391 | 20,14 |
| Z_Scratch | 190 | 9,79 |
| Pastry | 158 | 8,14 |
| Stains | 72 | 3,71 |
| Dirtiness | 55 | 2,83 |

**Décision** : pas de rééchantillonnage dans le pipeline. Le split est stratifié, et le traitement du déséquilibre relève de la modélisation. `Other_Faults` regroupe des défauts divers : on peut s'attendre à ce qu'elle soit difficile à séparer des autres classes.

## 5. Redondance

Ces 9 variables se recalculent exactement (à l'arrondi à 4 décimales près). Largeur = `X_Maximum − X_Minimum`, hauteur = `Y_Maximum − Y_Minimum`.

| Variable | Formule vérifiée |
|---|---|
| `LogOfAreas` | log10(`Pixels_Areas`) |
| `Log_X_Index` | log10(largeur) |
| `Log_Y_Index` | log10(hauteur) |
| `Empty_Index` | 1 − `Pixels_Areas` / (largeur × hauteur) |
| `Square_Index` | min(largeur, hauteur) / max(largeur, hauteur) |
| `Outside_X_Index` | largeur / `Length_of_Conveyer` |
| `Edges_X_Index` | largeur / `X_Perimeter` |
| `Edges_Y_Index` | hauteur / `Y_Perimeter` |
| `Luminosity_Index` | (`Sum_of_Luminosity` / `Pixels_Areas`) / 128 − 1 |

De plus, `TypeOfSteel_A400` = 1 − `TypeOfSteel_A300`.

**Décision** : toutes conservées. Ces formules sont utiles à l'équipe : l'API peut contrôler la cohérence d'une requête, et un drift sur l'aire apparaîtra aussi sur `LogOfAreas`.

## 6. Limites

- La source ne donne pas les unités ni la date des mesures. On ne peut donc pas vérifier une évolution dans le temps.
- Les étiquettes ne peuvent pas être vérifiées : on fait confiance à la source.
- L'effectif de test est faible pour `Dirtiness` (11) et `Stains` (14) : une seule erreur y fait varier le rappel de 7 à 9 points.

## 7. Reproduire ces résultats

| Contrôle | Où |
|---|---|
| Intégrité, complétude, validité, étiquetage | `src/data/validate.py` → `reports/validation_report.json` |
| Doublons, outliers | `src/data/prepare.py` → `reports/preparation_report.json` |
| Cohérence et redondance | `tests/test_quality.py` |
| Distributions et figures | `src/data/explore.py`, `reports/data_exploration_report.md` |
