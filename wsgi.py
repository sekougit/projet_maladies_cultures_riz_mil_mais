"""Point d'entrée WSGI pour gunicorn, lancé depuis la racine du projet.

Commande de démarrage (Render > Settings > Start Command) :
    gunicorn wsgi:server --workers 1 --threads 2 --timeout 180 --bind 0.0.0.0:$PORT
(« gunicorn wsgi:app » fonctionne aussi.)
"""
import sys
from pathlib import Path

# Les modules de l'application (layout, callbacks, modeles...) sont dans app/ et s'importent entre eux
sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))

from app import server  # noqa: E402  (app/app.py)

app = server
