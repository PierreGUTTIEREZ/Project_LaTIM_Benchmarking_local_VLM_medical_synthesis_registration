"""Uniquement synthétique, CPU ; aucun chargement de poids VLM."""

import torch
from torch.nn import functional as F

from learning import SmallUNet


def test_network_supervises_mm_field_on_cpu():
    torch.set_num_threads(2)
    torch.manual_seed(32)
    model = SmallUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    pair = torch.rand(1, 2, 12, 16, 16)
    target = torch.ones(1, 3, 12, 16, 16) * 2
    first = F.mse_loss(model(pair), target).item()
    for _ in range(8):
        loss = F.mse_loss(model(pair), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    prediction = model(pair)
    assert prediction.shape == target.shape
    assert torch.isfinite(prediction).all()
    assert F.mse_loss(prediction, target).item() < first


def test_training_checkpoint_and_evaluation_cpu(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np
    import SimpleITK as sitk

    import learning
    from common import config, read_json, sha256, write_json
    from geometry import field_image

    cfg = config()
    cfg["splits"] = {"train": [3], "validation": [7], "test": [8]}
    cfg["downstream"].update(steps=2, shape_zyx=[12, 16, 16])
    monkeypatch.setattr(learning, "config", lambda: cfg)
    bank, data = tmp_path / "bank", tmp_path / "data"
    rng = np.random.default_rng(32)
    for patient in [3, 7, 8]:
        folder = bank / f"case{patient:02}"
        folder.mkdir(parents=True)
        image = sitk.GetImageFromArray(rng.uniform(-900, 0, (12, 16, 16)).astype(np.float32))
        image.SetSpacing((1.5, 1.5, 2))
        for role in ["fixed", "moving"]:
            sitk.WriteImage(image, str(folder / f"{role}.nii.gz"))
        points = np.array([[6, 6, 6], [8, 8, 8]])
        (data / folder.name).mkdir(parents=True)
        np.save(data / folder.name / "fixed_points.npy", points)
        np.save(data / folder.name / "moving_points.npy", points + [2, 0, 0])
    field = field_image(np.zeros((12, 16, 16, 3), np.float32) + [2, 0, 0], image)
    path = bank / "case03" / "bspline" / "forward.nii.gz"
    path.parent.mkdir()
    sitk.WriteImage(field, str(path))
    write_json(bank / "run.json", {"fixture": "synthetic only"})
    selection = tmp_path / "selection.json"
    write_json(
        selection,
        {
            "seed": 32,
            "method": "random",
            "examples": [{"patient": 3, "variant": "bspline", "field_sha256": sha256(path)}],
        },
    )
    args = SimpleNamespace(
        bank=bank,
        data=data,
        selection=selection,
        out=tmp_path / "training",
        device="cpu",
        reservation=None,
    )
    learning.train(args)
    result = read_json(args.out / "test.json")
    assert result["patients"][0]["patient"] == 8
    assert np.isfinite(result["patients"][0]["tre_mean_mm"])
    assert len(read_json(args.out / "history.json")) == 1
    learning.train(args)
    assert read_json(args.out / "test.json") == result
    assert not torch.cuda.is_initialized()
