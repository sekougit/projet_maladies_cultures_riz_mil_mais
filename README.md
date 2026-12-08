# Détection des maladies du maïs, du mil et du riz par deep learning

Projet informatique - Master 1 Intelligence Artificielle - Dakar Institute of Technology.

Le projet entraîne un modèle de classification d'images par culture à partir de photos de feuilles. Les modèles sont des CNN préentraînés sur ImageNet, adaptés par apprentissage par transfert. Une application **Dash** permet ensuite de charger une photo et d'obtenir le diagnostic, la carte Grad-CAM et des conseils.

## Structure

```
.
├── app/                     Application Dash
│   ├── app.py               point d'entrée
│   ├── layout.py            mise en page (onglets Diagnostic / Performances / À propos)
│   ├── callbacks.py         interactions
│   ├── modeles.py           chargement des modèles entraînés
│   ├── predict.py           prédiction + Grad-CAM
│   ├── conseils.json        description et conseils par maladie
│   └── assets/style.css
├── data/<culture>/<classe>/ images (une sous-dossier par classe)
├── models/                  <culture>_best.keras + <culture>_meta.json (produits par les notebooks)
├── notebooks/
│   ├── pipeline_<culture>.ipynb        version locale (Jupyter / VS Code)
│   └── pipeline_<culture>_colab.ipynb  version Google Colab (projet sur Google Drive)
└── results/<culture>/       figures, historiques d'entraînement, points de contrôle, tableaux
```

## Données

| Culture | Dossiers attendus dans `data/<culture>/` | Source |
|---|---|---|
| Maïs | `Blight`, `Common_Rust`, `Gray_Leaf_Spot`, `Healthy` | Kaggle - *Corn or Maize Leaf Disease Dataset* (Smaranjit Ghose), issu de PlantVillage et PlantDoc |
| Riz | `Blast`, `Brown spot`, `Healthy`, `Leaf smut`, `Rice Tungro`, `Sheath blight` | Mendeley Data - *RiceLeafDiseaseBD* (DOI 10.17632/86s4jzj2m4.3) ; éventuellement Kaggle *Paddy Doctor* |
| Mil | `PESGL_DRECRO_exserohilum rostratum`, `PESGL_MOESBU_smut`, `PESGL_healthy leaves`, `PESGL_PYRISP_ Pyricularia sp`, `PESGL_SCLPGR_Sclerospora graminicola` | Zenodo (DOI 10.5281/zenodo.17086194), Burkina Faso |

Formats acceptés : JPG, PNG, BMP. Les noms de dossiers deviennent les noms de classes. Ils doivent correspondre aux clés de `app/conseils.json` pour que les conseils s'affichent.

## Ordre d'exécution

1. `pipeline_mais` : indépendant.
2. `pipeline_riz` : indépendant.
3. `pipeline_mil` : à lancer **après le riz**, car il teste aussi un transfert du modèle riz vers le mil. Si le modèle riz est absent, ce modèle est simplement ignoré.

Chaque notebook produit `models/<culture>_best.keras` et `models/<culture>_meta.json`, utilisés par l'application.

### Option A - Google Colab (recommandé : GPU gratuit)

1. Copier tout le dossier du projet sur Google Drive, par exemple dans `MyDrive/projet_maladies_cultures/`, avec les images dans `data/`.
2. Ouvrir `notebooks/pipeline_<culture>_colab.ipynb` avec Google Colab.
3. Choisir **Exécution > Modifier le type d'exécution > GPU (T4)**.
4. Si le dossier n'est pas `MyDrive/projet_maladies_cultures`, corriger `PROJECT_DIR` dans la cellule de configuration.
5. **Exécution > Tout exécuter**. Les images sont copiées une fois sur le disque de Colab pour accélérer la lecture. Les résultats et les modèles sont enregistrés sur le Drive.

### Option B - En local

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS : source venv/bin/activate)
pip install -r requirements.txt
cd notebooks
jupyter notebook                 # ouvrir pipeline_<culture>.ipynb
```

Sans GPU, l'entraînement est long : de plusieurs heures pour le riz à quelques dizaines de minutes pour le mil. Pour un test rapide, réduire `EPOCHS_HEAD`, `EPOCHS_FT` et la liste `MODELES` dans la cellule de configuration.

## Lancer l'application

Une fois au moins un modèle entraîné (les fichiers de `models/` peuvent être téléchargés depuis le Drive) :

```bash
python app/app.py
```

puis ouvrir <http://127.0.0.1:8050>.

## Déploiement sur Render

Les modèles (`models/*.keras`, exclus de Git) restent sur Google Drive. L'application lit chaque modèle **directement depuis son lien** au premier diagnostic de la culture, le garde en mémoire et ne le conserve pas sur le disque du serveur. En local, si `models/<culture>_best.keras` existe, il est utilisé à la place du lien.

### Ce qui va sur GitHub et ce qui reste sur Google Drive

| Élément | GitHub | Google Drive | Nécessaire à l'application en ligne |
|---|---|---|---|
| `app/`, `render.yaml`, `requirements*.txt`, `scripts/`, `notebooks/` | oui | - | oui (sauf notebooks et scripts) |
| `models/<culture>_meta.json`, `models/liens_modeles.json` | oui | - | **oui** |
| `results/<culture>/comparaison_modeles.csv`, `figures/`, `history/` | oui | - | oui (onglet Performances) |
| `models/<culture>_best.keras` | non (`.gitignore`) | **oui, partagé par lien** | **oui** : lu via son lien |
| `data/` (images), `results/<culture>/checkpoints/` | non | oui | non |

### Étapes

1. **Drive** : pour chaque `models/<culture>_best.keras` : clic droit > **Partager** > « Toute personne disposant du lien », Lecteur > **Copier le lien**.
2. **Liens** : les coller dans `models/liens_modeles.json` (ou, dans Render > Environment, les variables `MODELE_URL_MAIS`, `MODELE_URL_RIZ`, `MODELE_URL_MIL`, prioritaires).
3. **GitHub** : copier depuis le Drive `models/*_meta.json` et `results/<culture>/` (sauf `checkpoints/`), puis `git add .`, `git commit`, `git push`.
4. **Render** : New > Blueprint > choisir le dépôt > Apply.
5. **Vérifier** : au premier diagnostic d'une culture, les journaux affichent `[riz] chargement du modèle depuis son lien ...`. Cette première analyse prend quelques dizaines de secondes ; les suivantes sont immédiates.

Après un réentraînement : remplacer le fichier sur le Drive **en gardant le même lien** (clic droit > Gérer les versions), committer le nouveau `meta.json` et les figures, puis redéployer (ou redémarrer le service pour vider la mémoire).

### Mémoire et versions

- RAM mesurée : environ 0,7 à 0,9 Go dès le premier modèle, environ 1 Go avec les trois : instance **Standard (2 Go)** nécessaire.
- `tensorflow-cpu` et `keras` dans `requirements-deploy.txt` doivent avoir **les mêmes versions** que l'entraînement (`!pip show tensorflow keras` dans Colab).

### Test local

```bash
pip install -r requirements-deploy.txt
python app/app.py
```

Sans fichier `.keras` dans `models/`, l'application lit les modèles depuis leurs liens. `python scripts/telecharger_modeles.py` permet, si besoin, de les copier dans `models/` pour travailler hors ligne.

## Méthodologie (résumé)

| Étape | Choix | Référence |
|---|---|---|
| Nettoyage | suppression des doublons exacts, regroupement des quasi-doublons (pHash) | évite la fuite de données entre entraînement et test |
| Découpage | stratifié par groupes ; maïs et riz 70/15/15 ; mil 60/20/20 + validation croisée en 5 plis | - |
| Augmentation | retournements, rotation, zoom, contraste, luminosité | Shorten et Khoshgoftaar (2019) |
| Modèles | EfficientNetB0, DenseNet121, ResNet50, MobileNetV2, VGG16 | Tan et Le (2019), Too et al. (2019), He et al. (2016), Sandler et al. (2018), Coulibaly et al. (2019) |
| Entraînement | transfert en deux phases : tête (Adam 1e-3), puis fine-tuning des derniers blocs (1e-5), arrêt anticipé, pondération des classes | Pan et Yang (2010), Yosinski et al. (2014) |
| Référence | caractéristiques profondes + SVM linéaire | Sethy et al. (2020) |
| Évaluation | exactitude, précision, rappel, F1 macro, matrice de confusion, temps d'inférence, taille | - |
| Interprétabilité | Grad-CAM | Selvaraju et al. (2017) |

## Résultats publiés (points de comparaison)

| Culture | Référence | Résultat |
|---|---|---|
| Maïs | Zhang et al. (2018), GoogLeNet amélioré | exactitude 98,9 % |
| Riz | Sethy et al. (2020), ResNet50 + SVM | F1 0,9838 |
| Riz | Rahman et al. (2020), CNN léger | exactitude 93,3 % |
| Mil | Coulibaly et al. (2019), VGG16 transfert | exactitude 95 % |
| Mil | Kundu et al. (2021), Custom-Net | exactitude 98,78 % |

Ces travaux utilisent d'**autres jeux de données**. La méthode reproduit leurs choix, mais les scores obtenus dépendent de vos images : qualité, nombre, conditions de terrain, doublons. Ils peuvent être plus bas, en particulier sur des images de terrain (riz) ou sur un très petit jeu (mil). C'est un résultat à discuter dans le mémoire, pas un échec.
