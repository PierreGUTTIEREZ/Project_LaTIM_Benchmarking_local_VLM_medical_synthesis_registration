#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preparer_png.py
===============
Prépare les volumes CT (.nii.gz) pour les VLM : coupes axiales en PNG.

Même recette que le notebook preparation_volumes_vlm.ipynb (README de la
machine, section 6) :
  - volume remis en orientation standard (RAS) d'après l'en-tête ;
  - 16 coupes axiales équidistantes, du haut (tête) vers le bas ;
  - fenêtrage en couleur : R (-1024/1024), G (-135/215), B (0/80) ;
  - chaque coupe en 896 x 896, PNG sans perte ;
  - une mosaïque des coupes à 30, 50 et 70 % ;
  - un manifeste.json (quelle coupe du volume = quel PNG).

Sortie : <sortie>/<nom_du_volume>/coupes_16/slice_01..16.png
                                  /mosaique_3.png
                                  /manifeste.json
         <sortie>/apercu/<nom_du_volume>.jpg  (petite image de contrôle)

Usage (sur la machine) :
  python preparer_png.py                         # tout export_vlm/ -> pngs_vlm/
  python preparer_png.py --entree export_vlm --sortie pngs_vlm
  python preparer_png.py --seulement case6        # seulement les fichiers qui contiennent "case6"
  python preparer_png.py --inverser-z             # si le foie apparaît en haut du volume
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow manque. Dans le venv : pip install pillow")

N_COUPES = 16
TAILLE = 896
MOSAIQUE_POSITIONS = (0.30, 0.50, 0.70)
FENETRES = [(-1024, 1024), (-135, 215), (0, 80)]   # R, G, B


def charger_volume(chemin, inverser_z=False):
    img = nib.load(str(chemin))
    orientation = "".join(nib.aff2axcodes(img.affine))
    img_ras = nib.as_closest_canonical(img)
    vol = np.asanyarray(img_ras.dataobj).astype(np.float32)
    if inverser_z:                       # en-tête faux en z : on remet le haut en haut
        vol = vol[:, :, ::-1]
    spacing = tuple(float(s) for s in img_ras.header.get_zooms()[:3])
    return vol, orientation, spacing


def indices_equidistants(nb_total, n):
    n = min(n, nb_total)
    idx = np.linspace(0, nb_total - 1, n).round().astype(int)
    return idx[::-1]                       # du haut (tête) vers le bas


def indices_mosaique(nb_total, positions):
    return [int(round((1 - p) * (nb_total - 1))) for p in positions]


def coupe_axiale(vol, k):
    # avant du patient en haut, droite du patient à gauche de l'écran
    return vol[:, :, k].T[::-1, ::-1]


def fenetrage_rgb(coupe_hu):
    canaux = []
    for bas, haut in FENETRES:
        x = (np.clip(coupe_hu, bas, haut) - bas) / (haut - bas) * 255.0
        canaux.append(x.astype(np.uint8))
    return Image.fromarray(np.stack(canaux, axis=-1), "RGB").resize((TAILLE, TAILLE))


def preparer_volume(chemin, dossier_sortie, inverser_z=False):
    vol, orientation, spacing = charger_volume(chemin, inverser_z)
    nz = vol.shape[2]
    nom = Path(chemin).name.replace(".nii.gz", "").replace(".nii", "")
    sortie = Path(dossier_sortie) / nom
    dossier_coupes = sortie / f"coupes_{N_COUPES}"
    dossier_coupes.mkdir(parents=True, exist_ok=True)

    coupes = []
    for rang, k in enumerate(indices_equidistants(nz, N_COUPES), start=1):
        fichier = f"slice_{rang:02d}.png"
        fenetrage_rgb(coupe_axiale(vol, k)).save(dossier_coupes / fichier)
        coupes.append({"slice": rang, "fichier": fichier, "z_voxel": int(k),
                       "position_depuis_haut_pct": round(100 * (nz - 1 - k) / max(nz - 1, 1), 1)})

    tuiles = [fenetrage_rgb(coupe_axiale(vol, k)) for k in indices_mosaique(nz, MOSAIQUE_POSITIONS)]
    mosaique = Image.new("RGB", (TAILLE * len(tuiles), TAILLE))
    for i, tuile in enumerate(tuiles):
        mosaique.paste(tuile, (i * TAILLE, 0))
    mosaique.save(sortie / "mosaique_3.png")

    manifeste = {
        "volume": Path(chemin).name,
        "orientation_fichier": orientation,
        "z_inverse": bool(inverser_z),
        "taille": list(vol.shape),
        "spacing_mm": spacing,
        "n_coupes": len(coupes),
        "taille_png": TAILLE,
        "fenetres_hu_rgb": FENETRES,
        "mosaique_positions": list(MOSAIQUE_POSITIONS),
        "coupes": coupes,
    }
    (sortie / "manifeste.json").write_text(json.dumps(manifeste, indent=2))

    # Aperçu léger (pour vérifier à l'œil sans télécharger les gros PNG)
    apercu_dir = Path(dossier_sortie) / "apercu"
    apercu_dir.mkdir(parents=True, exist_ok=True)
    mosaique.resize((3 * 300, 300)).save(apercu_dir / f"{nom}.jpg", quality=85)

    return sortie, orientation, vol.shape, float(vol.min())


def main():
    p = argparse.ArgumentParser(description="Volumes .nii.gz -> PNG pour les VLM")
    p.add_argument("--entree", default="export_vlm")
    p.add_argument("--sortie", default="pngs_vlm")
    p.add_argument("--inverser-z", action="store_true",
                   help="si le haut et le bas sont inversés (en-tête faux en z)")

    p.add_argument("--seulement", default=None, help="ne traiter que les fichiers contenant ce texte")
    a = p.parse_args()

    volumes = sorted(Path(a.entree).glob("*.nii*"))
    if a.seulement:
        volumes = [v for v in volumes if a.seulement in v.name]
    if not volumes:
        sys.exit(f"Aucun volume trouvé dans {a.entree}")

    print(f"{len(volumes)} volumes -> {a.sortie}/\n")
    for v in volumes:
        try:
            sortie, orient, taille, vmin = preparer_volume(v, a.sortie, a.inverser_z)
        except Exception as e:                               # noqa: BLE001
            print(f"ÉCHEC {v.name} : {e}")
            continue
        alerte = "" if vmin < -500 else "   <-- minimum pas en HU ?"
        print(f"OK  {v.name:28s} orientation {orient} taille {taille}{alerte}")
    print(f"\nAperçus légers : {a.sortie}/apercu/")


if __name__ == "__main__":
    main()
