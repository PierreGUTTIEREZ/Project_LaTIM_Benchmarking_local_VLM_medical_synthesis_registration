"""Campagne simulée : aucun VLM ni GPU, fichiers temporaires synthétiques seulement."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from benchmark import freeze, run_benchmark
from common import config, read_json, sha256, write_json


def test_pilot_freeze_resume_and_model_failure(monkeypatch, tmp_path):
    import benchmark

    cfg = config()
    cfg["models"] = ["mock:vision", "tencent/WeVisOne-VL-4B"]
    monkeypatch.setattr(benchmark, "config", lambda: cfg)

    @contextmanager
    def no_gpu(reservation, scope=None):
        yield datetime.now(timezone.utc) + timedelta(hours=1)

    monkeypatch.setattr(benchmark, "gpu_session", no_gpu)
    monkeypatch.setattr(benchmark, "compute_processes", lambda **kwargs: [])
    monkeypatch.setattr(
        benchmark,
        "api",
        lambda endpoint: {"models": [{"name": "mock:vision", "digest": "fake-digest"}]}
        if endpoint == "tags"
        else {"models": []},
    )

    class FakeJudge:
        def __init__(self, *args):
            pass

        def close(self):
            pass

    def failed_model(*args):
        raise ValueError("mock loader error; not an inference result")

    monkeypatch.setattr(benchmark, "OllamaJudge", FakeJudge)
    monkeypatch.setattr(benchmark, "TencentJudge", failed_model)
    monkeypatch.setattr(
        benchmark,
        "measure",
        lambda *args: {
            "status": "ok",
            "judgment": {"score": 50, "reason": "mock fixture only"},
            "raw": '{"score":50,"reason":"mock fixture only"}',
            "latency_client_seconds": 0,
            "vram_board_peak_mib": None,
        },
    )
    renders = tmp_path / "renders"
    renders.mkdir()
    image = renders / "synthetic.png"
    image.write_bytes(b"mock image input only")
    manifest = [
        {
            "id": f"p{p}_{v}_{c}_{layout}",
            "patient": p,
            "split": "pilot",
            "variant": v,
            "condition": c,
            "layout": layout,
            "image": image.name,
            "sha256": sha256(image),
        }
        for p in [1, 2]
        for v in ["identity", "rigid_control", "bspline", "fold"]
        for c in ["alignment", "plausibility"]
        for layout in ["axial", "multiplanar"]
    ]
    write_json(renders / "manifest.json", manifest)
    models = tmp_path / "models.json"
    write_json(
        models,
        {
            "models": {
                "mock:vision": {"engine": "ollama", "digest": "fake-digest"},
                "tencent/WeVisOne-VL-4B": {
                    "engine": "transformers",
                    "snapshot": "/mock",
                    "files_sha256": {},
                },
            }
        },
    )
    args = SimpleNamespace(
        stage="pilot",
        frozen=None,
        models=models,
        renders=renders,
        out=tmp_path / "pilot",
        reservation=tmp_path / "unused.json",
        only=None,
    )
    run_benchmark(args)
    outputs = sorted((args.out / "responses").glob("*.json"))
    assert len(outputs) == len(manifest)
    before = outputs[0].read_bytes()
    run_benchmark(args)
    assert outputs[0].read_bytes() == before
    frozen = tmp_path / "frozen.json"
    freeze(args.out, renders, models, frozen)
    result = read_json(frozen)
    assert result["active_models"] == ["mock:vision"]
    assert result["pilot_capabilities"]["tencent/WeVisOne-VL-4B"]["valid"] == 0
    assert result["layout"] == "multiplanar"
    axial = tmp_path / "frozen_axial.json"
    freeze(args.out, renders, models, axial, layout="axial")
    assert read_json(axial)["layout"] == "axial"
    with pytest.raises(ValueError, match="déjà figé"):
        freeze(args.out, renders, models, axial, layout="multiplanar")
    outputs[0].unlink()
    with pytest.raises(ValueError, match="incomplet"):
        freeze(args.out, renders, models, frozen)
    cfg["ollama"]["num_ctx"] = 2048
    with pytest.raises(ValueError, match="Configuration différente"):
        run_benchmark(args)
