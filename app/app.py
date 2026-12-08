"""Point d'entrée de l'application Dash.

Lancement (depuis la racine du projet) :
    python app/app.py
puis ouvrir http://127.0.0.1:8050 dans le navigateur.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import dash  # noqa: E402

from callbacks import enregistrer_callbacks  # noqa: E402
from layout import creer_layout  # noqa: E402

app = dash.Dash(__name__, title="Diagnostic des maladies des cultures", suppress_callback_exceptions=True)
server = app.server  # pour un déploiement avec gunicorn : gunicorn app:server
# Icône de l'onglet : assets/favicon.ico (détectée par Dash) ; icône d'écran d'accueil sur téléphone :
app.index_string = app.index_string.replace(
    "{%favicon%}", '{%favicon%}\n        <link rel="apple-touch-icon" href="' + app.get_asset_url("apple-touch-icon.png") + '">')
app.layout = creer_layout()
enregistrer_callbacks(app)

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
