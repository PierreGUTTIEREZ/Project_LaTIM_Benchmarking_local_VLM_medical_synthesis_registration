#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
creer_masques.py
================
Crée un masque des poumons pour l'image fixe (T00) de chaque cas DIR-Lab.

Méthode (simple, par seuillage) :
  1. on garde les voxels "sombres" (HU < -320) : air + poumons ;
  2. on enlève l'air extérieur (tout ce qui touche les bords gauche/droite/
     avant/arrière de l'image) ;
  3. on garde le plus gros bloc restant (et le 2e s'il est assez gros :
     les deux poumons peuvent être séparés) ;
  4. on bouche les trous (vaisseaux) et on élargit un peu le masque.

Sortie : results_variantes/masques/CaseN_T00_mask.nii.gz (1 = poumon).
Le volume affiché sert de contrôle : des poumons font environ 2 à 8 litres.

Usage :
  python creer_masques.py                 # cas 1 à 10
  python creer_masques.py --cases 6 7
"""
import argparse
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

SEUIL_HU = -320

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")))
    p.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--sortie", type=Path, help="dossier où écrire les masques")
    a = p.parse_args(argv)
    base = Path(a.base_dir)
    sortie = a.sortie or base / "results_variantes" / "masques"
    sortie.mkdir(parents=True, exist_ok=True)

    for cas in a.cases:
        img = nib.load(str(base / "data" / f"Case{cas}" / "T00.nii.gz"))
        vol = np.asarray(img.dataobj, dtype=np.float32)

        sombre = vol < SEUIL_HU
        etiquettes, _ = ndi.label(sombre)
        bords = np.unique(np.concatenate([
            etiquettes[0].ravel(), etiquettes[-1].ravel(),
            etiquettes[:, 0].ravel(), etiquettes[:, -1].ravel()]))
        tailles = np.bincount(etiquettes.ravel())
        tailles[0] = 0
        tailles[bords] = 0                       # air extérieur
        ordre = np.argsort(tailles)[::-1]
        if tailles[ordre[0]] == 0:
            print(f"Case {cas}: aucun poumon trouvé, masque non créé")
            continue
        garder = [ordre[0]]
        if len(ordre) > 1 and tailles[ordre[1]] > 0.1 * tailles[ordre[0]]:
            garder.append(ordre[1])
        masque = np.isin(etiquettes, garder)
        masque = ndi.binary_closing(masque, iterations=3)
        masque = ndi.binary_dilation(masque, iterations=2)

        litres = masque.sum() * np.prod(img.header.get_zooms()[:3]) / 1e6
        chemin = sortie / f"Case{cas}_T00_mask.nii.gz"
        nib.save(nib.Nifti1Image(masque.astype(np.uint8), img.affine), str(chemin))
        alerte = "" if 1.5 <= litres <= 9 else "   <-- volume inhabituel, à vérifier dans ITK-SNAP"
        print(f"Case {cas}: {litres:4.1f} litres ({100 * masque.mean():4.1f} % de l'image) "
              f"-> {chemin.name}{alerte}")


if __name__ == "__main__":
    main()
