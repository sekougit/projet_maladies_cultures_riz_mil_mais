"""Chargement des modèles entraînés et de leurs métadonnées.

Deux formats sont acceptés, reconnus d'après le contenu du fichier :
  - .tflite (produit par scripts/convertir_tflite.py) : lu avec le moteur LiteRT, sans TensorFlow.
    Environ 300 Mo de RAM : c'est le format à déployer sur une instance de 512 Mo.
  - .keras : lu avec TensorFlow / Keras (usage local ou instance de 2 Go).

Ordre de recherche : models/<culture>_best.tflite, puis models/<culture>_best.keras, puis le lien Google Drive
(variables MODELE_URL_<CULTURE> du fichier .env). Un modèle lu depuis un lien est placé dans le
dossier temporaire du serveur (effacé à chaque redémarrage) : il n'est téléchargé qu'une fois par démarrage, et le
moteur TFLite le lit directement depuis ce fichier, ce qui économise la RAM.
"""
import json
import os
import tempfile
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from drive import format_modele, lien_modele, telecharger

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = RACINE / "models"
DOSSIER_RESULTATS = RACINE / "results"

CULTURES = {"mais": "Maïs", "riz": "Riz", "mil": "Mil"}

DOSSIER_TEMPORAIRE = Path(tempfile.gettempdir()) / "modeles_cultures"

_cache = {}
_verrou = threading.Lock()  # évite deux téléchargements simultanés du même modèle


def chemin_local(culture):
    for extension in (".tflite", ".keras"):
        chemin = DOSSIER_MODELES / f"{culture}_best{extension}"
        if chemin.exists():
            return chemin
    return None


def chemin_meta(culture):
    return DOSSIER_MODELES / f"{culture}_meta.json"


def est_disponible(culture):
    """Vrai si les métadonnées existent et si le modèle est présent localement ou accessible par un lien."""
    return chemin_meta(culture).exists() and (chemin_local(culture) is not None or lien_modele(culture) is not None)


def charger_meta(culture):
    if not chemin_meta(culture).exists():
        return None
    return json.loads(chemin_meta(culture).read_text(encoding="utf-8"))


class ModeleLite:
    """Modèle TensorFlow Lite : prétraitement, réseau et cartes d'activation dans un seul graphe."""

    format = "tflite"

    def __init__(self, chemin):
        try:
            from ai_edge_litert.interpreter import Interpreter  # moteur léger (déploiement)
        except ImportError:  # sinon, l'interpréteur inclus dans TensorFlow (environnement d'entraînement)
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter
        # model_path : le fichier est projeté en mémoire (mmap) au lieu d'être copié en RAM
        self._interp = Interpreter(model_path=str(chemin), num_threads=int(os.environ.get("THREADS_MODELE", "2")))
        self._interp.allocate_tensors()
        self._entree = self._interp.get_input_details()[0]["index"]
        sorties = {len(d["shape"]): d["index"] for d in self._interp.get_output_details()}
        self._probas, self._cam = sorties[2], sorties.get(4)
        self._verrou = threading.Lock()  # un interpréteur TFLite ne s'utilise pas depuis deux fils à la fois

    def executer(self, image):
        """image : tableau (taille, taille, 3), pixels RGB 0-255. Renvoie (probabilités, cartes ou None)."""
        with self._verrou:
            self._interp.set_tensor(self._entree, np.asarray(image, dtype=np.float32)[None])
            self._interp.invoke()
            probas = self._interp.get_tensor(self._probas)[0].copy()
            cartes = self._interp.get_tensor(self._cam)[0].copy() if self._cam is not None else None
        return probas, cartes


def _ouvrir(chemin):
    if format_modele(chemin) == "tflite":
        return ModeleLite(chemin)
    import keras  # import tardif : seulement pour un modèle .keras

    return keras.models.load_model(chemin, compile=False)


def charger_modele(culture):
    """Renvoie (modèle, métadonnées). Le modèle est gardé en mémoire après le premier appel.
    Le modèle est un ModeleLite (fichier .tflite) ou un modèle Keras (fichier .keras)."""
    with _verrou:
        if culture not in _cache:
            if not est_disponible(culture):
                raise FileNotFoundError(
                    f"Modèle introuvable pour « {CULTURES.get(culture, culture)} » : définissez MODELE_URL_{culture.upper()} "
                    f"dans le fichier .env et ajoutez {culture}_meta.json dans models/."
                )
            # Hébergement à mémoire limitée : MODELES_EN_MEMOIRE=1 ne garde que le dernier modèle utilisé
            maximum = int(os.environ.get("MODELES_EN_MEMOIRE", "3"))
            while len(_cache) >= maximum:
                ancien, _ = _cache.pop(next(iter(_cache)))
                del ancien
                if not isinstance(ancien, ModeleLite):
                    import gc

                    import keras

                    keras.backend.clear_session()
                    gc.collect()

            local = chemin_local(culture)
            if local is not None:
                modele = _ouvrir(local)
            else:
                # Lecture depuis le lien Drive, une seule fois par démarrage du serveur
                temporaire = DOSSIER_TEMPORAIRE / f"{culture}_best.modele"
                if not temporaire.exists():
                    DOSSIER_TEMPORAIRE.mkdir(parents=True, exist_ok=True)
                    print(f"[{culture}] chargement du modèle depuis son lien ...", flush=True)
                    telecharger(lien_modele(culture), temporaire)
                modele = _ouvrir(temporaire)
            _cache[culture] = (modele, charger_meta(culture))
        return _cache[culture]


def comparaison(culture):
    """Tableau de comparaison des modèles produit par le notebook (ou None)."""
    f = DOSSIER_RESULTATS / culture / "comparaison_modeles.csv"
    return pd.read_csv(f) if f.exists() else None


def figure(culture, nom):
    f = DOSSIER_RESULTATS / culture / "figures" / nom
    return f if f.exists() else None
