"""Télécharge les modèles dans models/ (facultatif).

L'application n'en a pas besoin : elle lit chaque modèle directement depuis son lien Google Drive
au premier diagnostic (voir app/drive.py et app/modeles.py). Ce script sert à travailler hors ligne :
une fois models/<culture>_best.keras présent, l'application l'utilise au lieu du lien.
    python scripts/telecharger_modeles.py
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "app"))

from drive import lien_modele, telecharger  # noqa: E402

DOSSIER = RACINE / "models"


def main():
    erreurs = 0
    for culture in ("mais", "riz", "mil"):
        destination = DOSSIER / f"{culture}_best.keras"
        if destination.exists():
            print(f"[{culture}] déjà présent ({destination.stat().st_size / 1e6:.1f} Mo)")
            continue
        url = lien_modele(culture)
        if not url:
            print(f"[{culture}] aucun lien défini")
            continue
        try:
            print(f"[{culture}] téléchargement ...")
            telecharger(url, destination)
            print(f"[{culture}] OK ({destination.stat().st_size / 1e6:.1f} Mo)")
        except Exception as exc:
            erreurs += 1
            print(f"[{culture}] ÉCHEC : {exc}", file=sys.stderr)
    sys.exit(1 if erreurs else 0)


if __name__ == "__main__":
    main()
