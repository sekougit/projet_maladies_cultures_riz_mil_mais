"""Prédiction et explication Grad-CAM pour une image chargée dans l'interface."""
import base64
import io

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
from matplotlib import colormaps  # noqa: E402

from modeles import ModeleLite, charger_modele  # noqa: E402

_PRETRAITEMENTS = None


def pretraitements():
    # Même prétraitement que dans les notebooks (dictionnaire BACKBONES)
    global _PRETRAITEMENTS
    if _PRETRAITEMENTS is None:
        import keras

        a = keras.applications
        _PRETRAITEMENTS = {
            "EfficientNetB0": a.efficientnet.preprocess_input,
            "ResNet50": a.resnet.preprocess_input,
            "DenseNet121": a.densenet.preprocess_input,
            "MobileNetV2": a.mobilenet_v2.preprocess_input,
            "VGG16": a.vgg16.preprocess_input,
        }
    return _PRETRAITEMENTS


def decoder_upload(contents):
    """Convertit le contenu base64 de dcc.Upload en image PIL RGB."""
    _, donnees = contents.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(donnees))).convert("RGB")


def image_en_base64(image, format_="PNG"):
    tampon = io.BytesIO()
    image.save(tampon, format=format_)
    return f"data:image/{format_.lower()};base64," + base64.b64encode(tampon.getvalue()).decode()


def redimensionner(image, taille):
    """Redimensionnement bilinéaire identique à tf.image.resize (pixels centrés, sans anticrénelage),
    écrit en NumPy pour ne pas dépendre de TensorFlow. Renvoie un tableau float32 (taille, taille, 3)."""
    src = np.asarray(image, dtype=np.uint8)
    h, w = src.shape[:2]

    def axe(n_entree):
        pos = (np.arange(taille, dtype=np.float64) + 0.5) * (n_entree / taille) - 0.5
        bas = np.floor(pos)
        poids = (pos - bas).astype(np.float32)
        i0 = np.clip(bas, 0, n_entree - 1).astype(np.int64)
        i1 = np.clip(np.ceil(pos), 0, n_entree - 1).astype(np.int64)
        return i0, i1, poids

    y0, y1, wy = axe(h)
    x0, x1, wx = axe(w)
    haut = src[y0][:, x0].astype(np.float32) * (1 - wx[None, :, None]) + src[y0][:, x1] * wx[None, :, None]
    bas = src[y1][:, x0].astype(np.float32) * (1 - wx[None, :, None]) + src[y1][:, x1] * wx[None, :, None]
    return np.clip(haut * (1 - wy[:, None, None]) + bas * wy[:, None, None], 0, 255)


def preparer(image, meta):
    """Renvoie l'image redimensionnée (uint8, pour l'affichage) et l'entrée du modèle (0-255, float32)."""
    img = redimensionner(image, int(meta["img_size"]))
    return img.astype("uint8"), img


def gradcam(modele, x, nom_couche, classe):
    import keras
    import tensorflow as tf

    modele_grad = keras.Model(modele.inputs, [modele.get_layer(nom_couche).output, modele.output])
    with tf.GradientTape() as tape:
        cartes, preds = modele_grad(tf.convert_to_tensor(x), training=False)
        score = preds[:, classe]
    grads = tape.gradient(score, cartes)
    poids = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(cartes[0] * poids, axis=-1)).numpy()
    return cam / (cam.max() + 1e-8)


def superposer(img, cam, alpha=0.4):
    carte = Image.fromarray(np.uint8(cam * 255)).resize((img.shape[1], img.shape[0]), Image.BILINEAR)
    couleurs = colormaps["jet"](np.asarray(carte) / 255.0)[..., :3]
    melange = (1 - alpha) * img / 255.0 + alpha * couleurs
    return Image.fromarray(np.uint8(np.clip(melange, 0, 1) * 255))


def carte_activation(cartes, classe):
    """Carte d'activation de classe (CAM) calculée dans le modèle TFLite : ReLU puis normalisation."""
    cam = np.maximum(cartes[..., classe], 0)
    return cam / (cam.max() + 1e-8)


def predire(culture, image):
    """Renvoie un dictionnaire : classes, probabilités, classe prédite, confiance, images (base64)."""
    modele, meta = charger_modele(culture)
    img, x = preparer(image, meta)
    if isinstance(modele, ModeleLite):
        proba, cartes = modele.executer(x)
    else:
        x = pretraitements()[meta["architecture"]](x[None].copy())
        proba, cartes = np.asarray(modele(x, training=False))[0], None
    k = int(proba.argmax())
    resultat = {
        "classes": meta["classes"],
        "probabilites": proba.tolist(),
        "indice": k,
        "classe": meta["classes"][k],
        "confiance": float(proba[k]),
        "image_entree": image_en_base64(Image.fromarray(img)),
        "gradcam": None,
    }
    try:
        if isinstance(modele, ModeleLite):
            cam = carte_activation(cartes, k) if cartes is not None else None
        else:
            cam = gradcam(modele, x, meta["couche_gradcam"], k)
        if cam is not None:
            resultat["gradcam"] = image_en_base64(superposer(img, cam))
    except Exception as exc:  # la carte est un complément : la prédiction reste affichée
        resultat["erreur_gradcam"] = str(exc)
    return resultat
