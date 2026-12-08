"""Chargement des modèles entraînés et de leurs métadonnées.

Le modèle est lu depuis models/<culture>_best.keras s'il existe (usage local), sinon directement depuis
son lien Google Drive (models/liens_modeles.json ou variable MODELE_URL_<CULTURE>) : il est alors gardé
en mémoire, sans rester sur le disque du serveur.
"""
import json
import os
import tempfile
import threading
from pathlib import Path

import pandas as pd

from drive import lien_modele, telecharger

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = RACINE / "models"
DOSSIER_RESULTATS = RACINE / "results"

CULTURES = {"mais": "Maïs", "riz": "Riz", "mil": "Mil"}

_cache = {}
_verrou = threading.Lock()  # évite deux téléchargements simultanés du même modèle


def chemin_modele(culture):
    return DOSSIER_MODELES / f"{culture}_best.keras"


def chemin_meta(culture):
    return DOSSIER_MODELES / f"{culture}_meta.json"


def est_disponible(culture):
    """Vrai si les métadonnées existent et si le modèle est présent localement ou accessible par un lien."""
    return chemin_meta(culture).exists() and (chemin_modele(culture).exists() or lien_modele(culture) is not None)


def charger_meta(culture):
    if not chemin_meta(culture).exists():
        return None
    return json.loads(chemin_meta(culture).read_text(encoding="utf-8"))


def charger_modele(culture):
    """Renvoie (modèle Keras, métadonnées). Le modèle est gardé en mémoire après le premier appel."""
    with _verrou:
        if culture not in _cache:
            if not est_disponible(culture):
                raise FileNotFoundError(
                    f"Modèle introuvable pour « {CULTURES.get(culture, culture)} » : ajoutez son lien Drive dans "
                    f"models/liens_modeles.json et {culture}_meta.json dans models/."
                )
            import gc

            import keras  # import tardif : l'interface démarre même sans TensorFlow chargé

            # Hébergement à mémoire limitée : MODELES_EN_MEMOIRE=1 ne garde que le dernier modèle utilisé
            maximum = int(os.environ.get("MODELES_EN_MEMOIRE", "3"))
            while len(_cache) >= maximum:
                _cache.pop(next(iter(_cache)))
                keras.backend.clear_session()
                gc.collect()

            if chemin_modele(culture).exists():
                modele = keras.models.load_model(chemin_modele(culture), compile=False)
            else:
                # Lecture depuis le lien Drive : fichier temporaire supprimé dès que le modèle est en mémoire
                with tempfile.TemporaryDirectory() as dossier:
                    temporaire = Path(dossier) / f"{culture}_best.keras"
                    print(f"[{culture}] chargement du modèle depuis son lien ...", flush=True)
                    telecharger(lien_modele(culture), temporaire)
                    modele = keras.models.load_model(temporaire, compile=False)
            _cache[culture] = (modele, charger_meta(culture))
        return _cache[culture]


def comparaison(culture):
    """Tableau de comparaison des modèles produit par le notebook (ou None)."""
    f = DOSSIER_RESULTATS / culture / "comparaison_modeles.csv"
    return pd.read_csv(f) if f.exists() else None


def figure(culture, nom):
    f = DOSSIER_RESULTATS / culture / "figures" / nom
    return f if f.exists() else None
