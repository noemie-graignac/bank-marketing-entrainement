import pandera.pandas as pa
import pytest

from mlops_projet.data.load import DATA_PATH, load_bank_data
from mlops_projet.data.schema import validate_bank_data

# sur GitHub, data/ n'existe pas : ces tests sont sautés (le fichier n'est pas dans Git)
pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="pas de data/ sur GitHub")
                                

@pytest.fixture
def df():
    return load_bank_data()


def test_donnees_valides(df):
    validate_bank_data(df)


def test_colonne_renommee(df):
    casse = df.rename(columns={"balance": "solde"})
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)


def test_age_negatif(df):
    casse = df.copy()
    casse.loc[0, "age"] = -5
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)


def test_cible_inconnue(df):
    casse = df.copy()
    casse.loc[0, "y"] = "peut-etre"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)


def test_campaign_trop_elevee(df):
    casse = df.copy()

    casse.loc[0, "campaign"] = 150


def test_pdays_trop_grand(df):
    casse = df.copy()
    casse.loc[0, "pdays"] = 5000
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)
