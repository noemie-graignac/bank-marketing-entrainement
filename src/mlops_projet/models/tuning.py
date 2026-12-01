import argparse

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.data.split import charger_et_decouper
from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline

GRILLES: dict[str, dict[str, list]] = {
    "logreg": {
        "modele__C": [0.01, 0.1, 1.0],
    },
    "hgb": {
        "modele__learning_rate": [0.05, 0.1],
        "modele__max_depth": [3, None],
    },
    "rf": {
        "modele__max_depth": [10, None],
        "modele__min_samples_leaf": [1, 5],
    },
    "knn": {
        "modele__n_neighbors": [25, 50, 100],
    },
}


def rechercher(
    model: str,
    scaler: str,
    X: pd.DataFrame,
    y: pd.Series,
) -> GridSearchCV:
    """Lance une recherche par grille en validation croisée sur (X, y)."""
    if model not in GRILLES:
        raise ValueError(f"Grille indisponible pour le modèle: {model}")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=build_pipeline(model=model, scaler=scaler),
        param_grid=GRILLES[model],
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X, y)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    args = parser.parse_args()

    X_train, _, _, y_train, _, _ = charger_et_decouper()
    grid = rechercher(args.model, args.scaler, X_train, y_train)

    means = grid.cv_results_["mean_test_score"]
    stds = grid.cv_results_["std_test_score"]
    params_list = grid.cv_results_["params"]

    for mean_score, std_score, params in zip(means, stds, params_list, strict=True):
        print(f"  {params} -> PR AUC (CV) = {mean_score:.3f} (+/- {std_score:.3f})")

    print(f"Meilleurs paramètres ({args.model}-{args.scaler}): {grid.best_params_}")
    print(f"Meilleur score PR AUC (CV) = {grid.best_score_:.3f}")


if __name__ == "__main__":
    main()
