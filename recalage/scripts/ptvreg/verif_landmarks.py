#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verif_landmarks.py
==================
Vérifie que les landmarks sont bien alignés avec les images, pour chaque cas.

Idée : on recalcule le TRE après recalage en retournant les landmarks selon
chaque axe (x, y, z et leurs combinaisons). Si un retournement donne un TRE
beaucoup plus bas que "aucun", les landmarks de ce cas ne sont pas dans le
même sens que l'image. Lecture seule : aucun fichier n'est modifié.

Usage :
  python verif_landmarks.py
  python verif_landmarks.py --results-root results_variantes/baseline --cases 6
"""
import argparse
import os
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates


def echantillon(vol, pts):
    return map_coordinates(vol, pts.T, order=1, mode="nearest")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path(os.getenv("LATIM_REGISTRATION_DIR", Path.home() / "registration")))
    p.add_argument("--results-root", default=None)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)))
    a = p.parse_args(argv)
    base = Path(a.base_dir)
    res = Path(a.results_root) if a.results_root else base / "results_new"


    for cas in a.cases:
        fixe = nib.load(str(base / "data" / f"Case{cas}" / "T00.nii.gz"))
        mobile = nib.load(str(base / "data" / f"Case{cas}" / "T50.nii.gz"))
        flow = nib.load(str(res / f"Case{cas}" / "flow.nii.gz")).get_fdata(dtype=np.float32)
        img = np.asarray(fixe.dataobj, dtype=np.float32)
        lm = base / "data" / "landmarks" / f"Case{cas}"
        p0 = np.loadtxt(lm / "T00.txt") - 1
        p1 = np.loadtxt(lm / "T50.txt") - 1
        taille = np.array(fixe.shape) - 1

        print(f"\nCase {cas} {fixe.shape}")
        lignes = []
        for fx, fy, fz in product([0, 1], repeat=3):
            masque = np.array([fx, fy, fz], bool)
            q0 = np.where(masque, taille - p0, p0)
            q1 = np.where(masque, taille - p1, p1)
            d = np.column_stack([echantillon(flow[..., c], q0) for c in range(3)])
            tre = np.linalg.norm(
                nib.affines.apply_affine(mobile.affine, q0 + d)
                - nib.affines.apply_affine(mobile.affine, q1), axis=1).mean()
            hu = np.median(echantillon(img, q0))
            nom = "".join(n for n, f in zip("xyz", (fx, fy, fz)) if f) or "aucun"
            lignes.append((tre, nom, hu))
        meilleur = min(lignes)[1]
        for tre, nom, hu in lignes:
            print(f"   retournement {nom:5s} | TRE après {tre:6.3f} mm | "
                  f"HU médian aux landmarks {hu:7.1f}{'   <-- meilleur' if nom == meilleur else ''}")


if __name__ == "__main__":
    main()
