"""Lecture des modèles depuis des liens Google Drive (ou tout autre lien direct).

Un lien de partage Drive (« Toute personne disposant du lien ») est converti en lien de téléchargement direct.
Pour les gros fichiers, Google renvoie d'abord une page d'avertissement (pas d'analyse antivirus) :
le formulaire de cette page est lu pour obtenir le fichier.
"""
import html.parser
import os
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

TAILLE_MIN = 100_000  # un vrai modèle fait plusieurs Mo ; en dessous, c'est une page d'erreur
DRIVE_DOWNLOAD = "https://drive.usercontent.google.com/download"
RACINE = Path(__file__).resolve().parent.parent

# Noms des variables qui contiennent les liens des modèles (valeurs dans le fichier .env, jamais dans le code)
VARIABLES_LIENS = {
    "mais": "MODELE_URL_MAIS",
    "riz": "MODELE_URL_RIZ",
    "mil": "MODELE_URL_MIL",
}


def _charger_env():
    """Charge le fichier .env (non versionné) : à la racine du projet en local, ou fichier secret Render.
    Une variable déjà définie (par exemple dans Render > Environment) n'est pas écrasée."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for fichier in (RACINE / ".env", Path("/etc/secrets/.env")):
        if fichier.exists():
            load_dotenv(fichier, override=False)


_charger_env()


def lien_modele(culture):
    """Lien du modèle lu dans la variable d'environnement correspondante (voir VARIABLES_LIENS), ou None."""
    nom = VARIABLES_LIENS.get(culture, f"MODELE_URL_{culture.upper()}")
    url = os.environ.get(nom, "").strip().strip('"').strip("'")
    return url if url.startswith("http") else None


def id_google_drive(url):
    """Renvoie l'identifiant du fichier si l'URL est un lien Google Drive, sinon None."""
    if "drive.google.com" not in url and "drive.usercontent.google.com" not in url:
        return None
    m = re.search(r"/file/d/([A-Za-z0-9_-]+)", url) or re.search(r"[?&]id=([A-Za-z0-9_-]+)", url)
    return m.group(1) if m else None


def url_directe(url):
    """Transforme un lien de partage Google Drive en lien de téléchargement direct."""
    fid = id_google_drive(url)
    if fid:
        return f"{DRIVE_DOWNLOAD}?id={fid}&export=download&confirm=t"
    return url


class _FormulaireDrive(html.parser.HTMLParser):
    """Lit la page « Impossible d'analyser ce fichier » de Google Drive (gros fichiers) pour en extraire le lien."""

    def __init__(self):
        super().__init__()
        self.action, self.champs = None, {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form" and a.get("action"):
            self.action = a["action"]
        elif tag == "input" and a.get("name") and a.get("type", "hidden") == "hidden":
            self.champs[a["name"]] = a.get("value", "")


def _ouvrir(url):
    requete = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (telecharger-modeles)"})
    return urllib.request.urlopen(requete, timeout=600)


def telecharger(url, destination):
    temporaire = destination.with_suffix(".part")
    reponse = _ouvrir(url_directe(url))
    if "text/html" in reponse.headers.get("Content-Type", ""):
        # Google Drive renvoie une page HTML (avertissement d'analyse antivirus) au lieu du fichier
        page = reponse.read().decode("utf-8", errors="replace")
        reponse.close()
        formulaire = _FormulaireDrive()
        formulaire.feed(page)
        if not formulaire.action or "id" not in formulaire.champs:
            raise RuntimeError("Google Drive a renvoyé une page HTML au lieu du fichier : vérifiez que le partage "
                               "est « Toute personne disposant du lien » (lecteur)")
        reponse = _ouvrir(formulaire.action + "?" + urllib.parse.urlencode(formulaire.champs))
        if "text/html" in reponse.headers.get("Content-Type", ""):
            reponse.close()
            raise RuntimeError("le fichier Google Drive n'est pas accessible publiquement (ou quota dépassé)")
    with reponse, open(temporaire, "wb") as f:
        shutil.copyfileobj(reponse, f, length=1 << 20)
    if temporaire.stat().st_size < TAILLE_MIN:
        temporaire.unlink()
        raise RuntimeError(f"fichier trop petit, le lien ne pointe probablement pas vers le modèle : {url}")
    if format_modele(temporaire) is None:
        temporaire.unlink()
        raise RuntimeError("le fichier téléchargé n'est ni un modèle .tflite ni un modèle .keras")
    temporaire.replace(destination)


def format_modele(chemin):
    """'tflite', 'keras' ou None, d'après le contenu du fichier (et non son nom)."""
    with open(chemin, "rb") as f:
        entete = f.read(8)
    if entete[4:8] == b"TFL3":  # identifiant des fichiers TensorFlow Lite
        return "tflite"
    if entete[:2] == b"PK":  # un fichier .keras est une archive zip
        return "keras"
    return None
