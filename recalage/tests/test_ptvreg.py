"""Vérifications des cas limites rencontrés en reprenant les scripts pTVreg."""

import csv

import nibabel as nib
import numpy as np
import pytest

from scripts.ptvreg.preparer_png import preparer_volume
from scripts.ptvreg.relance_recalage import maj_csv, stats_jacobien


def test_recalcul_en_echec_efface_la_mesure_precedente(tmp_path):
    path = tmp_path / "metrics.csv"
    maj_csv(path, 1, "baseline", status="evalue", tre_final_mean_mm="1,2345")
    maj_csv(path, 1, "baseline", status="eval_impossible")

    with path.open(encoding="utf-8-sig", newline="") as stream:
        (row,) = list(csv.DictReader(stream, delimiter=";"))
    assert row["status"] == "eval_impossible"
    assert row["tre_final_mean_mm"] == ""


def test_jacobien_sur_une_grille_sans_marge():
    jac = np.ones((3, 3, 3))
    assert stats_jacobien(jac, border=0) == (1, 1, 0)
    with pytest.raises(ValueError, match="incompatible"):
        stats_jacobien(jac, border=2)


def test_rendu_d_un_volume_avec_une_seule_coupe(tmp_path):
    image = tmp_path / "phantom.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((12, 12, 1), dtype=np.float32), np.eye(4)), image)
    out, *_ = preparer_volume(image, tmp_path / "pngs")
    assert (out / "coupes_16/slice_01.png").is_file()
    assert (out / "manifeste.json").is_file()
