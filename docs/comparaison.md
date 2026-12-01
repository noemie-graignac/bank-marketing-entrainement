# Comparaison des modèles et des normalisations

## 1. Résultats de la recherche d'hyperparamètres (PR AUC en validation croisée)

| Modèle | `standard` (`StandardScaler`) | `robust` (`RobustScaler`) | `minmax` (`MinMaxScaler`) | Meilleur réglage retenu |
| :--- | :---: | :---: | :---: | :--- |
| **logreg** (`LogisticRegression`) | `0.390` | `0.390` | `0.390` | `C = 1.0` (`0.390` sur les 3 scalers) |
| **hgb** (`HistGradientBoostingClassifier`) | `0.430` | `0.430` | `0.430` | `learning_rate = 0.05`, `max_depth = None` (`0.430` sur les 3 scalers) |
| **rf** (`RandomForestClassifier`) | `0.417` | `0.417` | `0.417` | `max_depth = None`, `min_samples_leaf = 5` (`0.417` sur les 3 scalers) |
| **knn** (`KNeighborsClassifier`) | `0.337` | `0.317` | `0.351` | `n_neighbors = 100` (`0.351` avec `minmax`, `0.337` avec `standard`) ; `n_neighbors = 50` (`0.317` avec `robust`) |

---

## 2. Analyse des résultats

### 1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi ?
* **Modèles insensibles à la normalisation (`hgb` et `rf`) :** Les modèles à base d'arbres de décision (`HistGradientBoostingClassifier` et `RandomForestClassifier`) conservent exactement le même score PR AUC (`0.430` et `0.417`) et les mêmes hyperparamètres optimaux quelle que soit la normalisation appliquée. En effet, un arbre partitionne l'espace en comparant chaque variable à des seuils ($x_j \le s$). Les normalisations utilisées (`StandardScaler`, `RobustScaler`, `MinMaxScaler`) sont des transformations affines strictement croissantes qui préservent l'ordre des observations : les coupures optimales restent donc équivalentes.
* **Modèle le plus sensible (`knn`) :** `KNeighborsClassifier` varie fortement selon le scaler (`0.317` en `robust`, `0.337` en `standard`, `0.351` en `minmax`). Contrairement aux arbres qui découpent par seuils, KNN calcule des distances (euclidiennes) entre clients dans l'espace des features : toute modification de l'échelle relative d'une variable change directement le voisinage le plus proche. *(La régression logistique utilise quant à elle des poids linéaires pénalisés en $L_2$ ; son optimum reste ici stable à `0.390` pour $C=1.0$, même si l'échelle affecte la vitesse de convergence du solveur et l'effet de la régularisation sur les petits $C$.)*

### 2. Pourquoi `knn` est-il le moins bon avec `RobustScaler` ?
* La variable `pdays` (nombre de jours écoulés depuis le dernier contact) vaut `-1` pour la grande majorité des clients (plus de 80 % des observations n'ont jamais été contactées auparavant).
* Par conséquent, son 1er quartile ($Q_1$), sa médiane et son 3e quartile ($Q_3$) sont tous égaux à `-1`, ce qui donne un écart interquartile nul ($\text{IQR} = Q_3 - Q_1 = 0$).
* Dans `scikit-learn`, lorsqu'un `RobustScaler` rencontre une colonne avec $\text{IQR} = 0$, il ne divise pas par l'IQR (il laisse l'écart brut après soustraction de la médiane, soit $x - (-1)$). Les quelques clients ayant un `pdays` positif (par exemple `100` à `800` jours) conservent donc des valeurs brutes très grandes face aux autres variables normalisées autour de `[-1, 1]`. Cette variable écrase le calcul des distances euclidiennes dans KNN et dégrade ses prédictions (`0.317`).

### 3. En `standard`, le meilleur $k$ de `knn` est `100`, le bord de la grille. Que faire ?
* Lorsque le meilleur hyperparamètre sélectionné se situe à la borne supérieure de la grille (`n_neighbors = 100` sur `[25, 50, 100]`), il est possible que l'optimum réel se trouve au-delà de `100` (un $k$ plus grand lisse davantage le bruit sur un jeu déséquilibré).
* **Action à mener :** Élargir la grille de recherche vers des valeurs supérieures (par exemple `[100, 150, 200, 300]`) et relancer la validation croisée afin de vérifier si la PR AUC continue d'augmenter ou finit par redescendre (sous-apprentissage).

### 4. Pourquoi chercher sur le `train` seulement, jamais sur la `validation` ni le `test` ?
* **Éviter la fuite de données (*data leakage*) et le surapprentissage de sélection :** Si l'on choisissait les hyperparamètres en évaluant sur `validation` ou `test`, les choix du modèle seraient optimisés spécifiquement pour ces jeux, ce qui biaiserait l'estimation de performance.
* **Respecter le rôle de chaque jeu :**
  * Le jeu **`train`** (via la validation croisée interne `StratifiedKFold`) sert à apprendre les paramètres et sélectionner les hyperparamètres.
  * Le jeu **`validation`** reste ainsi vierge pour choisir le seuil de décision métier (`meilleur_seuil`) et comparer équitablement les familles de modèles (`cout_val`).
  * Le jeu **`test`** n'est utilisé qu'une seule fois à la toute fin pour mesurer la performance réelle attendue en production (`cout_test`, `pr_auc`).