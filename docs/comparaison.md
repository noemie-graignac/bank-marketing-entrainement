# TP Seance 3 - Pipeline et MLflow

## Partie 1 - Donnees et modeles

### Decoupage des donnees

Train : 27126 clients.
Validation : 9042 clients.
Test : 9043 clients.

La stratification permet de conserver 11,7 % de souscriptions dans chaque ensemble.

### Pourquoi 46 colonnes et pas 19 ?

OneHotEncoder transforme les variables categorielles en plusieurs colonnes binaires, ce qui augmente le nombre de colonnes.

### Cout metier

La fonction cout_metier additionne le cout des appels et le cout des clients interesses non appeles.

Au seuil de 0.3 :
- Deux clients appeles : 2 * 5 = 10 euros.
- Un client manque : 1 * 50 = 50 euros.
- Cout total = 60 euros.

Le meilleur seuil parmi les trois proposes est 0.1, avec un cout de 15 euros.

### Comparaison des modeles

Resultats initiaux avant l'ajout des deux features manquantes.

| Modele | Standard | Robust | MinMax |
|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | 0.430 | 0.430 | 0.430 |
| rf | 0.417 | 0.417 | 0.417 |
| knn | 0.337 | 0.317 | 0.351 |

Meilleurs hyperparametres :

- logreg : C = 1.0
- hgb : learning_rate = 0.05, max_depth = None
- rf : max_depth = None, min_samples_leaf = 5
- knn : k = 100 en standard, 50 en robust et 100 en minmax.

### Questions

1. HGB et RF sont peu sensibles a la normalisation car ils utilisent des seuils. KNN est le plus sensible car il utilise les distances. Logreg utilise des poids et peut aussi etre influence par la normalisation.

2. KNN fonctionne moins bien avec RobustScaler car l'ecart interquartile de pdays est nul. Cette variable peut alors avoir trop d'importance dans le calcul des distances.

3. Le meilleur k est au bord de la grille. Il faut tester des valeurs superieures a 100.

4. On cherche les hyperparametres uniquement sur le train pour eviter les fuites de donnees et garder la validation et le test independants de la recherche.

## Partie 2 - Ruff et pytest

### Ruff

Ruff a detecte 5 erreurs I001 et une erreur F601.

La cle pdays etait presente deux fois dans le schema. La deuxieme declaration ecrasait la premiere. Nous avons conserve la regle comprise entre -1 et 900.

Resultat : All checks passed et 14 passed.

### Explication des tests

- test_toutes_les_colonnes : evite les colonnes manquantes ou dupliquees.
- test_proba_entre_0_et_1 : evite les probabilites invalides.
- test_normalisation_choisie : verifie que le bon scaler est utilise.
- test_deterministe : garantit la reproductibilite des predictions testees.
- test_categorie_inconnue : evite un plantage avec une categorie inconnue.
- test_noms_inconnus : verifie qu'un nom invalide provoque une ValueError.

Le premier test a detecte deux colonnes manquantes : deux_prets et contact_inconnu. Nous les avons ajoutees au pipeline.

Resultat : All checks passed et 26 passed.

### Verification des tests

A completer apres les manipulations de l'etape 4.

## Partie 3 - MLflow

### Resultats avec StandardScaler

| Modele | PR AUC CV | Seuil | Cout validation |
|---|---|---|---|
| hgb | 0.429 | 0.10 | 28570 euros |
| rf | 0.417 | 0.15 | 29270 euros |
| knn | 0.337 | 0.10 | 31955 euros |
| logreg | 0.390 | 0.10 | 32085 euros |

### Quel modele choisir et pourquoi ?

Nous choisissons HGB car il possede le cout de validation le plus faible, soit 28570 euros, avec un seuil de 0.10.

### Pourquoi choisir sur cout_val et pas cout_test ?

La validation sert a choisir le meilleur modele et son seuil. Le test doit rester independant pour evaluer les performances finales sans biais.

# TP Seance 4 - CI CD & réentrainement continu

## Partie 1 - Le registre de modèles
### 1. Pourquoi l’API de la séance 5 chargera-t-elle @champion, et non version 2 ?

Un alias est un pointeur qui peut être déplacé alors qu'une version est figée. L'API charge toujours le modèle en production : quand un meilleur modèle est promu, il suffit de déplacer l'alias, sans modifier le code ni redéployer. Cela permet aussi un retour arrière immédiat

### 2. Pourquoi le challenger doit-il être un autre type de modèle ?

Deux modèles du même type (par exemple deux hgb) feraient presque les mêmes erreurs, donc la comparaison n'apprendrait rien. Un modèle d'une autre famille (ici rf face à hgb) est un vrai concurrent et un repli crédible si le champion se dégrade





## Partie 3 - Dérive et réentraînement continu

### 1. Pourquoi avoir exclu la colonne month ?

On a exclu la colonne month car elle dépend de la saison.
Les mois changent naturellement entre les lots.
Cela ne signifie pas forcément que le comportement des clients a changé.

### 2. Pourquoi le contrat refuse-t-il le lot 3 ?

Le lot 3 ne respecte pas la règle taux_de_yes_plausible,
qui impose un taux de souscription compris entre 5 % et 25 %.
Ce n'est pas forcément une erreur dans les données,
mais une dérive du comportement des clients.

### 3. Pourquoi ne pas juger le nouveau modèle sur tout le lot 3 ?

Une moitié du lot 3 est utilisée pour entraîner le nouveau modèle.
Si on utilisait tout le lot pour l'évaluer, les résultats seraient biaisés.
On garde donc l'autre moitié pour comparer les deux modèles
sur des données qu'ils n'ont jamais vues.

### 4. Détection de la dérive

On compare les distributions des colonnes age, balance et campaign
du dernier lot avec celles de l'historique.
On utilise le PSI pour mesurer cette différence.
Si au moins une colonne dépasse 0.2, il y a une dérive.

| Lot | PSI age | PSI balance | PSI campaign | Verdict |
|---|---|---|---|---|
| lot_1 | 0.083 | 0.066 | 0.077 | Pas de dérive |
| lot_2 | 0.116 | 0.031 | 0.056 | Pas de dérive |
| lot_3 | 0.346 | 0.353 | 0.281 | Dérive |

Les valeurs des lots 1 et 2 sont celles du sujet.
Notre test du lot 3 confirme les valeurs attendues.

### 5. Réentraînement et promotion du modèle

On compare deux modèles HGB.

L'ancien modèle est entraîné uniquement sur l'historique.
Le nouveau modèle est entraîné sur l'historique, les deux premiers
lots et une moitié du lot 3.

On compare leurs coûts sur l'autre moitié du lot 3,
avec un seuil de 0.1.

Nos résultats :

| Modèle | Coût métier |
|---|---|
| Ancien | 43430 euros |
| Nouveau | 17620 euros |

Le nouveau modèle coûte 25810 euros de moins,
soit une réduction d'environ 59.4 %.

Il devient donc le nouveau champion.
Il correspond à la version 5 dans notre registre MLflow local.

### 6. Les hyperparamètres sont-ils les mêmes ?

Non, pas forcément. Dans le TP3, on utilisait GridSearchCV
pour rechercher les meilleurs hyperparamètres.

Dans le réentraînement, on utilise directement build_pipeline("hgb"),
qui utilise les hyperparamètres par défaut du HGB,
avec random_state fixé à 42.

Il n'est pas nécessaire de refaire la recherche à chaque
réentraînement, car cela prend du temps et des ressources.
On peut la refaire si les performances se dégradent
ou si les données changent beaucoup.
