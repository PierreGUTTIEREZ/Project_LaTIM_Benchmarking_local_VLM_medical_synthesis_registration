#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
creer_fusions.py
================
Crée une image de FUSION par paire (référence T00 + candidat), pour les VLM.

Couleurs : la référence T00 va dans le rouge et le bleu (magenta), le candidat
dans le vert.
  - là où les deux images coïncident -> gris / blanc ;
  - là où elles sont décalées        -> bords magenta et verts.
Le décalage est donc visible dans UNE seule image.

On utilise une coupe CORONALE (vue de face) passant par le milieu des poumons,
car la respiration fait surtout monter et descendre le diaphragme : c'est
dans cette vue que le décalage se voit le mieux.
Fenêtre poumon : -1000 à 200 HU. Proportions réelles respectées (z = 2,5 mm).

Entrées (sur la machine) :
  export_vlm/caseN_T00.nii.gz, caseN_T50.nii.gz, caseN_T50_recale.nii.gz
  data/landmarks/CaseN/T00.txt  (pour placer la coupe au milieu des poumons)
Sortie :
  pngs_vlm/fusions/caseN_non_recale.png et caseN_recale.png  (896 x 896)
  + contrôles : caseN_controle_identique.png (T00 contre T00, parfait)
                caseN_controle_decale.png    (T00 contre T00 décalé de 3 cm)
  + pour chaque image, une version _zoom.png recadrée sur les poumons
    (rectangle autour des landmarks + 3 cm de marge)

Usage :
  python creer_fusions.py --inverser-z
"""
import argparse
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

TAILLE = 896
FENETRE = (-1000, 200)


def charger(chemin, inverser_z):
    img = nib.as_closest_canonical(nib.load(str(chemin)))      # RAS
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    if inverser_z:
        vol = vol[:, :, ::-1]
    return vol, img.header.get_zooms()[:3]


MARGE_ZOOM_MM = 30      # marge autour des poumons pour les images zoomées


def landmarks_ras(base, cas, chemin_t00):
    """Les 300 landmarks (tous dans les poumons), convertis en indices voxel
    dans l'orientation RAS utilisée pour les images. None si absents."""
    f = base / "data" / "landmarks" / f"Case{cas}" / "T00.txt"
    if not f.exists():
        return None
    pts = np.loadtxt(f) - 1                                  # 1-based -> 0-based
    img = nib.load(str(chemin_t00))
    can = nib.as_closest_canonical(img)
    monde = nib.affines.apply_affine(img.affine, pts)
    return nib.affines.apply_affine(np.linalg.inv(can.affine), monde)


def cadre_zoom(idx, forme, zooms, inverser_z):
    """Rectangle (lignes, colonnes) autour des landmarks dans la coupe coronale
    affichée, avec une marge. forme = (nx, ny, nz) du volume."""
    nx, _, nz = forme
    z = idx[:, 2]
    lignes = z if inverser_z else (nz - 1 - z)              # même transformation que coupe_coronale
    colonnes = nx - 1 - idx[:, 0]
    mz, mx = MARGE_ZOOM_MM / zooms[2], MARGE_ZOOM_MM / zooms[0]
    l0, l1 = int(max(0, lignes.min() - mz)), int(min(nz, lignes.max() + mz + 1))
    c0, c1 = int(max(0, colonnes.min() - mx)), int(min(nx, colonnes.max() + mx + 1))
    return slice(l0, l1), slice(c0, c1)


def coupe_coronale(vol, y):
    # (x, z) -> lignes = z avec la tête en haut, colonnes = x avec la droite du patient à gauche
    return vol[:, y, :].T[::-1, ::-1]


def fenetre(c):
    bas, haut = FENETRE
    return ((np.clip(c, bas, haut) - bas) / (haut - bas) * 255).astype(np.uint8)


def vers_carre(rgb, zooms):
    """Remet les proportions réelles (pixel en mm) et centre dans un carré 896."""
    h_mm, w_mm = rgb.shape[0] * zooms[2], rgb.shape[1] * zooms[0]
    echelle = TAILLE / max(h_mm, w_mm)
    nouvelle = (max(1, round(w_mm * echelle)), max(1, round(h_mm * echelle)))
    im = Image.fromarray(rgb, "RGB").resize(nouvelle, Image.BILINEAR)
    fond = Image.new("RGB", (TAILLE, TAILLE))
    fond.paste(im, ((TAILLE - nouvelle[0]) // 2, (TAILLE - nouvelle[1]) // 2))
    return fond


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")))
    p.add_argument("--entree", default="export_vlm")
    p.add_argument("--sortie", type=Path, help="dossier où écrire les fusions")
    p.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--inverser-z", action="store_true")
    a = p.parse_args()

    base = Path(a.base_dir)
    ent = base / a.entree
    sortie = a.sortie or base / "pngs_vlm" / "fusions"
    sortie.mkdir(parents=True, exist_ok=True)

    for cas in a.cases:
        fichiers = [ent / f"case{cas}_{n}.nii.gz" for n in ("T00", "T50", "T50_recale")]
        manquants = [f.name for f in fichiers if not f.exists()]
        if manquants:
            print(f"Case {cas}: fichiers manquants {manquants}, ignoré")
            continue
        ref, zooms = charger(fichiers[0], a.inverser_z)
        idx = landmarks_ras(base, cas, fichiers[0])
        if idx is not None:
            y, source = int(round(np.median(idx[:, 1]))), "landmarks"
            cadre = cadre_zoom(idx, ref.shape, zooms, a.inverser_z)
        else:
            y, source, cadre = ref.shape[1] // 2, "milieu", None
        r = fenetre(coupe_coronale(ref, y))

        paires = {}
        for nom, fichier in (("non_recale", f"case{cas}_T50.nii.gz"),
                             ("recale", f"case{cas}_T50_recale.nii.gz")):
            cand, _ = charger(ent / fichier, a.inverser_z)
            paires[nom] = fenetre(coupe_coronale(cand, y))
        # Contrôles : référence contre elle-même (parfait) et décalée de 3 cm (énorme)
        paires["controle_identique"] = r.copy()
        dz = int(round(30 / zooms[2]))                        # 30 mm en nombre de lignes
        g = np.zeros_like(r)
        if dz == 0:
            g = r.copy()
        elif dz < r.shape[0]:
            g[dz:] = r[:-dz]                                      # le candidat descend de 3 cm
        paires["controle_decale"] = g

        for nom, g in paires.items():
            rgb = np.stack([r, g, r], axis=-1)                # magenta = T00, vert = candidat
            vers_carre(rgb, zooms).save(sortie / f"case{cas}_{nom}.png")
            if cadre is not None:                             # version recadrée sur les poumons
                vers_carre(np.ascontiguousarray(rgb[cadre]), zooms).save(
                    sortie / f"case{cas}_{nom}_zoom.png")
        print(f"Case {cas}: coupe coronale y = {y} ({source})"
              + (", + versions _zoom" if cadre is not None else ""))
    print(f"\nFusions : {sortie}")


if __name__ == "__main__":
    main()
