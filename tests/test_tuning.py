import pytest

from mlops_projet.models.pipeline import MODELES, build_pipeline
from mlops_projet.models.tuning import GRILLES, rechercher


@pytest.mark.parametrize("model", MODELES)
def test_noms_grille_acceptes_par_pipeline(model: str) -> None:
    pipe = build_pipeline(model)
    valeurs_test = {nom: valeurs[0] for nom, valeurs in GRILLES[model].items()}
    pipe.set_params(**valeurs_test)


def test_rechercher_best_params_dans_grille(jeu) -> None:
    X, y = jeu
    grid = rechercher("logreg", "standard", X, y)
    assert grid.best_params_["modele__C"] in GRILLES["logreg"]["modele__C"]
