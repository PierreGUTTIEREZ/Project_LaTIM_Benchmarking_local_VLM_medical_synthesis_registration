"""Contrôles analytiques et sélection équitable, exclusivement sur fixtures synthétiques."""

import numpy as np
import pytest
import SimpleITK as sitk

from common import config, read_json, write_json
from geometry import warp
from supplement import save, saved


def test_positive_and_shift_controls_have_known_tre(tmp_path):
    image = sitk.GetImageFromArray(np.full((16, 24, 40), -700, np.float32))
    image.SetSpacing((1.5, 1.5, 2.5))
    points = np.array([[10, 12, 10], [20, 15, 20]], float)
    for shift in [0, 1, 8]:
        u = np.zeros((16, 24, 40, 3), np.float32)
        u[..., 0] = shift
        folder = tmp_path / str(shift)
        row = save(folder, u, -u, image, image, points, points, {"bank_id": "fixture"})
        assert row["metrics"]["tre_mean_mm"] == pytest.approx(shift)
        assert row["metrics"]["inverse_mean_mm"] == pytest.approx(0)
        assert row["metrics"]["fold_fraction"] == 0
        assert saved(folder, "fixture")
        if not shift:
            np.testing.assert_array_equal(
                sitk.GetArrayFromImage(warp(image, u, image)), sitk.GetArrayFromImage(image)
            )
    (folder / "forward.nii.gz").write_bytes(b"corrupt fixture")
    with pytest.raises(ValueError, match="altéré"):
        saved(folder, "fixture")


def test_selection_reuses_two_runs_and_keeps_tre_out_of_vlm_ties(monkeypatch, tmp_path):
    import learning

    cfg = config()
    cfg["splits"] = {"train": [3], "validation": [7], "test": [8]}
    cfg["downstream"]["seeds"] = [32, 33]
    monkeypatch.setattr(learning, "config", lambda: cfg)
    bank, first, second, out = [tmp_path / name for name in ["bank", "old", "new", "selection"]]
    for source in [first, second]:
        write_json(source / "run.json", {"fixture": "synthetic only"})
    for variant, score, error in [("a", 90, 4), ("b", 90, 5), ("c", 90, 6), ("d", 20, 1)]:
        write_json(
            bank / "case03" / variant / "result.json",
            {
                "patient": 3,
                "split": "train",
                "variant": variant,
                "eligible_training": True,
                "metrics": {"fold_fraction": 0, "tre_mean_mm": error},
                "artifacts": {"forward.nii.gz": "fixture"},
            },
        )
        for repeat in range(3):
            source = second if variant == "d" else first
            write_json(
                source / "responses" / f"{variant}_{repeat}.json",
                {
                    "model": cfg["downstream"]["judge"],
                    "status": "ok",
                    "repeat": repeat,
                    "input": {
                        "condition": "alignment",
                        "split": "train",
                        "patient": 3,
                        "variant": variant,
                    },
                    "judgment": {"score": score},
                },
            )
    learning.choose(bank, [first, second], out)
    before = (out / "vlm_32.json").read_bytes()
    learning.choose(bank, [first, second], out)
    assert (out / "vlm_32.json").read_bytes() == before
    for seed in [32, 33]:
        selections = {
            method: read_json(out / f"{method}_{seed}.json")["examples"]
            for method in ["vlm", "random", "oracle"]
        }
        assert all(len(rows) == 2 for rows in selections.values())
        assert "d" not in {r["variant"] for r in selections["vlm"]}
        assert "d" in {r["variant"] for r in selections["oracle"]}
    (second / "responses/d_2.json").unlink()
    with pytest.raises(ValueError, match="Trois jugements"):
        learning.choose(bank, [first, second], out)


def test_calibration_does_not_mix_interphase_reference(monkeypatch):
    import scripts.supplement_report as report

    cfg = config()
    cfg["bootstrap_patients"] = 20
    monkeypatch.setattr(report, "config", lambda: cfg)
    rows = [
        {"patient": p, "variant": f"self_{shift}mm", "score": 100 - shift, "tre_mean_mm": shift}
        for p in [8, 9]
        for shift in [0, 1, 3, 8, 16]
    ]
    # Référence interphase contradictoire : elle ne doit pas influencer ce contrôle.
    rows.append({"patient": 8, "variant": "reference", "score": 0, "tre_mean_mm": 0})
    result = report.calibration(rows)
    assert result["n_inputs"] == 10
    assert result["rho"]["estimate"] == pytest.approx(1)
    assert result["auc"]["estimate"] == 1
    assert result["perfect_minus_16mm"]["estimate"] == 16


def test_gpu_queue_requires_stable_idle_and_times_out_without_launch(monkeypatch, tmp_path):
    import gpu
    import judges
    from scripts import supplement_background as background

    elapsed = [0]
    monkeypatch.setattr(background.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(
        background.time, "sleep", lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds)
    )
    monkeypatch.setattr(gpu, "gpu_memory", lambda: (1300, 0))
    monkeypatch.setattr(judges, "api", lambda method: {"models": []})
    monkeypatch.setattr(gpu, "compute_processes", lambda: [])
    background.wait_for_gpu(tmp_path, {}, timeout_seconds=30)
    assert elapsed[0] == 10  # Trois relevés sur dix secondes, aucun modèle chargé.
    monkeypatch.setattr(
        gpu, "compute_processes", lambda: [{"pid": "fixture", "executable": "other.py"}]
    )
    with pytest.raises(RuntimeError, match="occupé"):
        background.wait_for_gpu(tmp_path, {}, timeout_seconds=25)
    assert read_json(tmp_path / "pipeline-status.json")["gpu_blockers"][0]["pid"] == "fixture"
