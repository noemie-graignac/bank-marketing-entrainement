import pandas as pd
import pytest

from mlops_projet.data.load import DATA_PATH, load_bank_data
from mlops_projet.features.build import build_features, build_target

# sur GitHub, data/ n'existe pas : ces tests sont sautés (le fichier n'est pas dans Git)
pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="pas de data/ sur GitHub")

def test_pas_de_fuite():
    features = build_features(load_bank_data())
    assert "duration" not in features.columns
    assert "y" not in features.columns


def test_nouvelles_features():
    features = build_features(load_bank_data())
    assert set(features["deja_contacte"]) == {0, 1}
    assert set(features["solde_negatif"]) == {0, 1}
    assert set(features["tranche_age"]) == {"18-29", "30-45", "46-60", "61+"}


def test_cible():
    cible = build_target(load_bank_data())
    assert round(cible.mean(), 3) == 0.117


def test_meme_calcul_entrainement_et_prediction():
    df = load_bank_data()
    # à l'entraînement : tout le fichier
    entrainement = build_features(df).iloc[[0]].reset_index(drop=True)
    # en production : UN nouveau client, sans duration ni y
    client = df.iloc[0].drop(["duration", "y"]).to_dict()
    prediction = build_features(pd.DataFrame([client]))
    pd.testing.assert_frame_equal(entrainement, prediction)


def test_deux_prets():
    df = pd.DataFrame(
        {
            "housing": ["yes", "yes", "no", "no"],
            "loan": ["yes", "no", "yes", "no"],
            "contact": ["cellular", "telephone", "unknown", "cellular"],
            "pdays": [-1, -1, -1, -1],
            "balance": [100, 200, 300, 400],
            "campaign": [1, 1, 1, 1],
            "previous": [0, 0, 0, 0],
            "age": [25, 35, 45, 55],
        }
    )

    features = build_features(df)

    assert features["deux_prets"].tolist() == [1, 0, 0, 0]


def test_contact_inconnu():
    df = load_bank_data()
    feats = build_features(df)
    assert set(feats["contact_inconnu"].unique()) <= {0, 1}
    assert (feats["contact_inconnu"] == (df["contact"] == "unknown")).all()
