"""Mise en page de l'application Dash."""
from dash import dash_table, dcc, html

from modeles import CULTURES


def entete():
    return html.Header(className="entete", children=[
        html.H1("Diagnostic des maladies du maïs, du mil et du riz"),
        html.P("Détection par deep learning à partir d'une photo de feuille - Projet informatique, DIT"),
    ])


def onglet_diagnostic():
    return html.Div(className="grille", children=[
        html.Section(className="carte", children=[
            html.H2("1. Choisir la culture"),
            dcc.RadioItems(
                id="choix-culture",
                options=[{"label": nom, "value": cle} for cle, nom in CULTURES.items()],
                value="mais", className="choix-culture", inputClassName="radio",
                persistence=True, persistence_type="session",  # choix conservé si la page est actualisée
            ),
            html.Div(id="etat-modele", className="etat-modele"),
            html.H2("2. Charger une photo de feuille"),
            dcc.Upload(
                id="televersement", className="zone-upload", multiple=False, accept="image/*",
                children=html.Div(["Glissez-déposez une image ou ", html.A("cliquez pour choisir un fichier")]),
            ),
            html.Div(id="nom-fichier", className="nom-fichier"),
            html.Img(id="apercu", className="apercu"),
            html.Button("Analyser l'image", id="bouton-analyser", n_clicks=0, className="bouton"),
        ]),
        html.Section(className="carte", children=[
            html.H2("3. Résultat"),
            dcc.Loading(type="circle", children=[
                # Dernier diagnostic, conservé dans le navigateur (sessionStorage) : il réapparaît si la page est
                # actualisée et disparaît à la fermeture de l'onglet.
                dcc.Store(id="memoire-diagnostic", storage_type="session"),
                html.Div(id="resultat", children=html.P("Le diagnostic s'affichera ici.", className="discret")),
            ]),
        ]),
    ])


def onglet_performances():
    return html.Div(className="carte", children=[
        html.H2("Performances des modèles sur le jeu de test"),
        dcc.Dropdown(id="choix-culture-perf", value="mais", clearable=False,
                     persistence=True, persistence_type="session",
                     options=[{"label": nom, "value": cle} for cle, nom in CULTURES.items()]),
        html.Div(id="resume-modele", className="resume"),
        dash_table.DataTable(
            id="table-comparaison", page_size=10, sort_action="native",
            style_table={"overflowX": "auto"},
            style_cell={"fontFamily": "inherit", "padding": "6px", "textAlign": "center"},
            style_header={"backgroundColor": "#e8f0e3", "fontWeight": "bold"},
        ),
        html.Div(id="figures-performances", className="figures"),
    ])


def onglet_apropos():
    return html.Div(className="carte texte", children=[
        html.H2("À propos"),
        html.P("Cette application classe une photo de feuille de maïs, de riz ou de mil parmi plusieurs maladies "
               "à l'aide d'un réseau de neurones convolutif entraîné par apprentissage par transfert. "
               "La carte Grad-CAM montre les zones de l'image qui ont le plus contribué à la décision."),
        html.H3("Sources des images d'entraînement"),
        html.Ul([
            html.Li("Maïs : Corn or Maize Leaf Disease Dataset (Kaggle, Smaranjit Ghose), issu de PlantVillage et PlantDoc."),
            html.Li("Riz : RiceLeafDiseaseBD (Mendeley Data, DOI 10.17632/86s4jzj2m4.3) ; Paddy Doctor (Kaggle)."),
            html.Li("Mil : Image dataset of healthy and pathogen-affected pearl millet leaves "
                    "(Zenodo, DOI 10.5281/zenodo.17086194)."),
        ]),
        html.H3("Limites"),
        html.P("Le modèle ne reconnaît que les classes présentes dans les données d'entraînement. Une photo d'une autre "
               "plante ou d'une autre maladie sera classée dans la classe la plus proche. Le diagnostic est une aide : "
               "il ne remplace pas l'avis d'un agent technique."),
    ])


def creer_layout():
    return html.Div(className="page", children=[
        entete(),
        dcc.Tabs(id="onglets", value="diagnostic", className="onglets",
                 persistence=True, persistence_type="session", children=[
            dcc.Tab(label="Diagnostic", value="diagnostic", children=onglet_diagnostic()),
            dcc.Tab(label="Performances des modèles", value="performances", children=onglet_performances()),
            dcc.Tab(label="À propos", value="apropos", children=onglet_apropos()),
        ]),
        html.Footer("Projet informatique - Master 1 Intelligence Artificielle - Dakar Institute of Technology",
                    className="pied"),
    ])
