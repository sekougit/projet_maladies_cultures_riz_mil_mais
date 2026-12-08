"""Convertit les modèles Keras (models/<culture>_best.keras) en TensorFlow Lite pour un hébergement à 512 Mo.

À lancer là où se trouvent les modèles (Colab, avec le projet sur le Drive) :
    !python /content/drive/MyDrive/projet_maladies_cultures/scripts/convertir_tflite.py
ou en local :
    python scripts/convertir_tflite.py [mais riz mil] [--float16]

Pour chaque culture, produit models/<culture>_best.tflite qui contient, dans un seul graphe :
  - le prétraitement propre à l'architecture (identique aux notebooks) ;
  - le réseau, avec des poids quantifiés en int8 (quantification dynamique : taille divisée par 4, environ
    50 Mo de RAM pour ResNet50 au lieu de 130 en float16). Option --float16 : poids en float16, plus proches
    du modèle d'origine mais plus gourmands en mémoire ;
  - deux sorties : les probabilités et les cartes d'activation de classe (CAM) de la dernière couche
    convolutive, pondérées par les poids de la couche Dense. Pour une architecture « GAP + Dense », c'est
    la carte d'activation de Zhou et al. (2016), que Grad-CAM généralise (Selvaraju et al., 2017).
L'application n'a alors plus besoin de TensorFlow : le moteur LiteRT suffit.
Le script compare ensuite les prédictions Keras et TFLite sur des images de data/<culture>/ pour vérifier la
conversion : si la classe prédite diffère sur plus de 2 % des images, relancer avec --float16.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import keras  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "models"
DONNEES = RACINE / "data"

PRETRAITEMENTS = {
    "EfficientNetB0": keras.applications.efficientnet.preprocess_input,
    "ResNet50": keras.applications.resnet.preprocess_input,
    "DenseNet121": keras.applications.densenet.preprocess_input,
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "VGG16": keras.applications.vgg16.preprocess_input,
}


@keras.saving.register_keras_serializable(package="projet")
class PerteLissee(keras.losses.Loss):
    """Déclarée seulement pour pouvoir relire un modèle enregistré avec la perte des notebooks."""

    def __init__(self, lissage=0.1, name="perte_lissee", **kwargs):
        super().__init__(name=name, **kwargs)
        self.lissage = lissage

    def call(self, y_true, y_pred):
        y = tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), tf.shape(y_pred)[-1])
        return keras.losses.categorical_crossentropy(y, y_pred, label_smoothing=self.lissage)

    def get_config(self):
        return {**super().get_config(), "lissage": self.lissage}


def images_de_test(culture, taille, n=60):
    """Quelques vraies images si data/<culture>/ est disponible, sinon des images aléatoires."""
    chemins = sorted(p for p in (DONNEES / culture).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if chemins:
        pas = max(1, len(chemins) // n)
        lot = []
        for p in chemins[::pas][:n]:
            img = tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
            lot.append(tf.clip_by_value(tf.image.resize(img, (taille, taille)), 0, 255).numpy())
        return np.stack(lot).astype("float32"), "images réelles"
    rng = np.random.default_rng(0)
    return (rng.random((n, taille, taille, 3)) * 255).astype("float32"), "images aléatoires"


def convertir(culture, float16=False):
    chemin_keras, chemin_meta = DOSSIER / f"{culture}_best.keras", DOSSIER / f"{culture}_meta.json"
    if not chemin_keras.exists() or not chemin_meta.exists():
        print(f"[{culture}] ignoré : {chemin_keras.name} ou {chemin_meta.name} absent")
        return
    meta = json.loads(chemin_meta.read_text(encoding="utf-8"))
    taille, architecture = int(meta["img_size"]), meta["architecture"]
    modele = keras.models.load_model(chemin_keras, compile=False)
    dense = modele.get_layer("predictions")
    double = keras.Model(modele.inputs, [modele.get_layer(meta["couche_gradcam"]).output, modele.output])
    pretraitement = PRETRAITEMENTS[architecture]

    # Graphe exporté : image RGB 0-255 déjà redimensionnée (tf.image.resize bilinéaire, comme à l'entraînement)
    # -> prétraitement -> réseau -> probabilités + une carte d'activation par classe
    image = keras.Input((taille, taille, 3), name="image")
    x = keras.layers.Lambda(pretraitement, name="pretraitement")(image)
    cartes, probabilites = double(x)
    projection = keras.layers.Dense(dense.units, use_bias=False, name="cam")  # cartes x poids de la couche Dense
    cam = projection(cartes)
    projection.set_weights([dense.get_weights()[0]])
    exportable = keras.Model(image, [probabilites, cam], name=f"{culture}_tflite")

    convertisseur = tf.lite.TFLiteConverter.from_keras_model(exportable)
    convertisseur.optimizations = [tf.lite.Optimize.DEFAULT]  # seul : quantification dynamique int8 des poids
    if float16:
        convertisseur.target_spec.supported_types = [tf.float16]
    sortie = DOSSIER / f"{culture}_best.tflite"
    sortie.write_bytes(convertisseur.convert())
    print(f"[{culture}] {architecture} {taille} px : {chemin_keras.stat().st_size / 1e6:.1f} Mo (.keras) -> "
          f"{sortie.stat().st_size / 1e6:.1f} Mo (.tflite, {'float16' if float16 else 'int8'})")

    # Vérification : mêmes prédictions avec Keras et avec TFLite
    lot, origine = images_de_test(culture, taille)
    p_keras = modele.predict(pretraitement(lot.copy()), verbose=0)
    interp = tf.lite.Interpreter(model_path=str(sortie))
    interp.allocate_tensors()
    entree = interp.get_input_details()[0]["index"]
    sorties = {len(d["shape"]): d["index"] for d in interp.get_output_details()}
    p_lite = []
    for x in lot:
        interp.set_tensor(entree, x[None])
        interp.invoke()
        p_lite.append(interp.get_tensor(sorties[2])[0])
    p_lite = np.array(p_lite)
    accord = float((p_keras.argmax(1) == p_lite.argmax(1)).mean())
    ecart = float(np.abs(p_keras - p_lite).max())
    print(f"[{culture}] vérification sur {len(lot)} {origine} : même classe prédite {accord:.1%}, "
          f"écart max. de probabilité {ecart:.4f}")
    if accord < 0.98 and origine == "images réelles" and not float16:
        print(f"[{culture}] ATTENTION : accord inférieur à 98 %. Relancez avec --float16 pour cette culture.")


if __name__ == "__main__":
    options = [a for a in sys.argv[1:] if a.startswith("--")]
    cultures = [a for a in sys.argv[1:] if not a.startswith("--")] or ["mais", "riz", "mil"]
    for c in cultures:
        convertir(c, float16="--float16" in options)
