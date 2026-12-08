"""Interactions de l'application (callbacks Dash)."""
import base64
import json
from pathlib import Path

import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from modeles import CULTURES, charger_meta, comparaison, est_disponible, figure
from predict import decoder_upload, predire

CONSEILS = json.loads((Path(__file__).parent / "conseils.json").read_text(encoding="utf-8"))
SEUIL_CONFIANCE = 0.60


def _normaliser(texte):
    return " ".join(texte.lower().split())


def conseil(culture, classe):
    entrees = CONSEILS.get(culture, {})
    if classe in entrees:
        return entrees[classe]
    cles = {_normaliser(k): v for k, v in entrees.items()}
    return cles.get(_normaliser(classe), {"nom": classe, "agent": "-", "symptomes": "-", "conseils": []})


def figure_probabilites(resultat, culture):
    noms = [conseil(culture, c)["nom"] for c in resultat["classes"]]
    paires = sorted(zip(resultat["probabilites"], noms))
    couleurs = ["#2e7d32" if n == conseil(culture, resultat["classe"])["nom"] else "#b0bec5" for _, n in paires]
    fig = go.Figure(go.Bar(x=[p * 100 for p, _ in paires], y=[n for _, n in paires], orientation="h",
                           marker_color=couleurs, text=[f"{p:.1%}" for p, _ in paires], textposition="outside"))
    fig.update_layout(title="Probabilité par classe", xaxis=dict(title="%", range=[0, 110]),
                      margin=dict(l=10, r=10, t=40, b=10), height=60 + 38 * len(noms),
                      plot_bgcolor="white", paper_bgcolor="white")
    return fig


def image_fichier(chemin):
    return "data:image/png;base64," + base64.b64encode(Path(chemin).read_bytes()).decode()


def enregistrer_callbacks(app):

    @app.callback(Output("etat-modele", "children"), Input("choix-culture", "value"))
    def etat_modele(culture):
        if not est_disponible(culture):
            return html.Span(f"Aucun modèle entraîné pour cette culture : exécutez notebooks/pipeline_{culture}.ipynb.",
                             className="alerte")
        meta = charger_meta(culture)
        m = meta["metriques_test"]
        return html.Span(f"Modèle : {meta['modele']} | exactitude test {m['exactitude']:.1%} | "
                         f"F1 macro {m['f1_macro']:.3f}", className="ok")

    @app.callback(Output("apercu", "src"), Output("nom-fichier", "children"),
                  Input("televersement", "contents"), State("televersement", "filename"))
    def apercu(contents, nom):
        if contents is None:
            raise PreventUpdate
        return contents, nom

    @app.callback(Output("resultat", "children"), Input("bouton-analyser", "n_clicks"),
                  State("choix-culture", "value"), State("televersement", "contents"), prevent_initial_call=True)
    def analyser(_, culture, contents):
        if contents is None:
            return html.P("Chargez d'abord une image.", className="alerte")
        if not est_disponible(culture):
            return html.P("Le modèle de cette culture n'est pas encore entraîné.", className="alerte")
        try:
            image = decoder_upload(contents)
        except Exception:
            return html.P("Fichier illisible : choisissez une image JPG ou PNG.", className="alerte")
        r = predire(culture, image)
        info = conseil(culture, r["classe"])

        avertissement = None
        if r["confiance"] < SEUIL_CONFIANCE:
            avertissement = html.P(
                f"Confiance faible ({r['confiance']:.0%}) : le résultat est incertain. Reprenez une photo nette d'une "
                "feuille, bien éclairée, ou demandez l'avis d'un technicien.", className="alerte")

        images = [html.Figure([html.Img(src=r["image_entree"]), html.Figcaption("Image analysée")])]
        if r["gradcam"]:
            images.append(html.Figure([html.Img(src=r["gradcam"]),
                                       html.Figcaption("Grad-CAM : zones déterminantes pour la décision")]))

        return html.Div([
            html.Div(className="diagnostic", children=[
                html.Span(CULTURES[culture], className="pastille"),
                html.H3(info["nom"]),
                html.P(f"Confiance : {r['confiance']:.1%}", className="confiance"),
            ]),
            avertissement,
            dcc.Graph(figure=figure_probabilites(r, culture), config={"displayModeBar": False}),
            html.Div(images, className="images-resultat"),
            html.Div(className="conseils", children=[
                html.H4("Informations et conseils"),
                html.P([html.B("Agent : "), info.get("agent", "-")]),
                html.P([html.B("Symptômes : "), info.get("symptomes", "-")]),
                html.Ul([html.Li(c) for c in info.get("conseils", [])]),
                html.P(CONSEILS.get("_avertissement", ""), className="discret"),
            ]),
        ])

    @app.callback(Output("resume-modele", "children"), Output("table-comparaison", "data"),
                  Output("table-comparaison", "columns"), Output("figures-performances", "children"),
                  Input("choix-culture-perf", "value"))
    def performances(culture):
        meta = charger_meta(culture)
        if meta is None:
            return html.P("Aucun résultat : exécutez le notebook de cette culture.", className="alerte"), [], [], []
        m = meta["metriques_test"]
        resume = html.P([html.B(f"Modèle déployé : {meta['modele']} ({meta['architecture']}, {meta['img_size']} px). "),
                         f"Exactitude {m['exactitude']:.2%}, précision {m['precision_macro']:.3f}, "
                         f"rappel {m['rappel_macro']:.3f}, F1 macro {m['f1_macro']:.3f}. "
                         f"Entraîné le {meta.get('date', '-')}."])
        df = comparaison(culture)
        data, colonnes = [], []
        if df is not None:
            df = df.round(4)
            data = df.to_dict("records")
            colonnes = [{"name": c, "id": c} for c in df.columns]
        figs = []
        for nom, titre in ((f"matrice_confusion_{meta['modele']}.png", "Matrice de confusion"),
                           (f"gradcam_{meta['modele']}.png", "Exemples Grad-CAM"),
                           ("comparaison_modeles.png", "Comparaison des modèles"),
                           (f"courbes_{meta['modele']}.png", "Courbes d'apprentissage")):
            f = figure(culture, nom)
            if f:
                figs.append(html.Figure([html.Img(src=image_fichier(f)), html.Figcaption(titre)]))
        return resume, data, colonnes, figs
