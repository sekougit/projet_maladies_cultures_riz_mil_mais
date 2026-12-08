"""Interactions de l'application (callbacks Dash)."""
import base64
import json
from pathlib import Path

import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dcc, html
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


def bloc_figure(culture, nom_fichier, titre, classe):
    """Figure du dossier results/<culture>/figures/, ou un message si elle n'existe pas encore."""
    f = figure(culture, nom_fichier)
    contenu = (html.Img(src=image_fichier(f), alt=titre) if f
               else html.P(f"Figure absente : {nom_fichier}", className="discret"))
    return html.Figure([html.Figcaption(titre, className="titre-figure"), contenu], className=f"bloc-figure {classe}")


def disposition_figures(culture, modele):
    """Onglet Performances : matrice de confusion à gauche ; courbes puis comparaison à droite ;
    exemples Grad-CAM sur toute la largeur en dessous."""
    return html.Div(className="disposition-perf", children=[
        bloc_figure(culture, f"matrice_confusion_{modele}.png", "Matrice de confusion", "zone-matrice"),
        bloc_figure(culture, f"courbes_{modele}.png", "Courbes d'apprentissage", "zone-courbes"),
        bloc_figure(culture, "comparaison_modeles.png", "Comparaison des modèles", "zone-comparaison"),
        bloc_figure(culture, f"gradcam_{modele}.png", "Exemples Grad-CAM", "zone-gradcam"),
    ])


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
                  Input("televersement", "contents"), Input("memoire-diagnostic", "modified_timestamp"),
                  State("televersement", "filename"), State("memoire-diagnostic", "data"))
    def apercu(contents, _, nom, memoire):
        if ctx.triggered_id == "televersement" and contents is not None:
            return contents, nom
        # Page actualisée : la photo n'est plus chargée, on réaffiche l'image analysée (redimensionnée)
        if contents is None and memoire and memoire.get("resultat"):
            return memoire["resultat"]["image_entree"], memoire.get("nom_fichier")
        raise PreventUpdate

    @app.callback(Output("memoire-diagnostic", "data"), Input("bouton-analyser", "n_clicks"),
                  State("choix-culture", "value"), State("televersement", "contents"),
                  State("televersement", "filename"), prevent_initial_call=True)
    def analyser(_, culture, contents, nom):
        if contents is None:
            return {"erreur": "Chargez d'abord une image (après une actualisation de la page, la photo doit être "
                              "chargée à nouveau pour une nouvelle analyse)."}
        if not est_disponible(culture):
            return {"erreur": "Le modèle de cette culture n'est pas encore entraîné."}
        try:
            image = decoder_upload(contents)
        except Exception:
            return {"erreur": "Fichier illisible : choisissez une image JPG ou PNG."}
        try:
            r = predire(culture, image)
        except Exception as exc:
            return {"erreur": f"Le modèle n'a pas pu être chargé ou exécuté : {exc}"}
        return {"culture": culture, "nom_fichier": nom, "resultat": r}

    @app.callback(Output("resultat", "children"), Input("memoire-diagnostic", "modified_timestamp"),
                  State("memoire-diagnostic", "data"))
    def afficher(_, memoire):
        if not memoire:
            return html.P("Le diagnostic s'affichera ici.", className="discret")
        if memoire.get("erreur"):
            return html.P(memoire["erreur"], className="alerte")
        culture, r = memoire["culture"], memoire["resultat"]
        info = conseil(culture, r["classe"])

        avertissement = None
        if r["confiance"] < SEUIL_CONFIANCE:
            avertissement = html.P(
                f"Confiance faible ({r['confiance']:.0%}) : le résultat est incertain. Reprenez une photo nette d'une "
                "feuille, bien éclairée, ou demandez l'avis d'un technicien.", className="alerte")

        images = [html.Figure([html.Img(src=r["image_entree"]), html.Figcaption("Image analysée")])]
        if r["gradcam"]:
            images.append(html.Figure([html.Img(src=r["gradcam"]),
                                       html.Figcaption("Carte d'activation (CAM) : zones déterminantes pour la décision")]))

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
        figs = disposition_figures(culture, meta["modele"])
        return resume, data, colonnes, figs
