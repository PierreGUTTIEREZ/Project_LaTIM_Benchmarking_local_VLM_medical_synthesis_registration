from pathlib import Path

import numpy as np
import pytest

from analyze import auc, clustered_interval
from benchmark import measure
from common import bind_run, config
from judges import PROMPTS, OllamaJudge, validate
from render import mosaic


@pytest.mark.parametrize(
    "raw",
    [
        '{"score": true, "reason": "x"}',
        '{"score": 42.0, "reason": "x"}',
        '{"score": 101, "reason": "x"}',
        '{"score": -1, "reason": "x"}',
        '{"score": "42", "reason": "x"}',
        '{"score": 42, "reason": " "}',
        '{"score": 42, "reason": "x", "extra": 0}',
        "```json\n{}\n```",
        "[]",
        '{"score": 50, "reason": "' + "x" * 241 + '"}',
    ],
)
def test_reject_invalid_json(raw):
    with pytest.raises((ValueError, TypeError)):
        validate(raw)


def test_valid_json_and_ollama_payload(monkeypatch, tmp_path):
    import judges

    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic fixture only")
    calls = []

    def fake_api(endpoint, payload):
        calls.append((endpoint, payload))
        return {"message": {"content": '{"score": 42, "reason": "mock response"}'}}

    monkeypatch.setattr(judges, "api", fake_api)
    judge = OllamaJudge("fake:test", config()["ollama"])
    raw, _ = judge.judge(image, PROMPTS["alignment"])
    assert validate(raw)["score"] == 42
    payload = calls[0][1]
    assert payload["think"] is False
    assert payload["options"]["temperature"] == 0
    assert len(payload["messages"][0]["images"]) == 1
    assert "mock" not in payload["messages"][0]["content"]


def test_reprise_refuse_configuration_change(tmp_path):
    first = bind_run(tmp_path, {"stage": "test", "prompt": "a"})
    assert bind_run(tmp_path, {"stage": "test", "prompt": "a"}) == first
    with pytest.raises(ValueError, match="Configuration différente"):
        bind_run(tmp_path, {"stage": "test", "prompt": "b"})


def test_patient_splits_and_renders():
    cfg = config()
    assert set(cfg["splits"]["train"]).isdisjoint(cfg["splits"]["test"])
    f = np.zeros((20, 24, 24), dtype=np.float32) - 500
    for layout, size in [("axial", (960, 320)), ("multiplanar", (960, 640))]:
        image = mosaic(f, f, (1, 1, 2.5), "alignment", layout, cfg["render"])
        assert image.size == size
        pixels = np.array(image)
        np.testing.assert_array_equal(pixels[..., 0], pixels[..., 1])
        np.testing.assert_array_equal(pixels[..., 1], pixels[..., 2])


def test_measure_retains_invalid_raw_without_score(monkeypatch):
    import benchmark

    class FakeJudge:
        def judge(self, image, prompt):
            return "None", {"message": {"content": "None"}}

    monkeypatch.setattr(benchmark, "gpu_memory", lambda: (1234, 0))
    result = measure(FakeJudge(), Path("synthetic.png"), "test")
    assert result["status"] == "invalid_json"
    assert result["raw"] == "None" and "judgment" not in result


def test_auc_and_patient_bootstrap():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1
    assert auc([1, 1], [True, False]) == 0.5
    assert auc([1, 2], [True, True]) is None
    rows = [{"patient": 1, "value": 0}] * 20 + [{"patient": 2, "value": 100}] * 20
    result = clustered_interval(rows, lambda rr: float(np.mean([r["value"] for r in rr])), n=100)
    assert result["patients"] == 2 and result["ci95"] == [0, 100]


def test_disabled_reservation_never_queries_gpu(tmp_path, monkeypatch):
    import gpu
    from common import write_json

    def forbidden_call(*args, **kwargs):
        raise AssertionError("Aucun accès GPU ne doit précéder la réservation")

    monkeypatch.setattr(gpu.subprocess, "check_output", forbidden_call)
    reservation = tmp_path / "reservation.json"
    write_json(reservation, {"enabled": False})
    with pytest.raises(RuntimeError, match="GPU désactivé"):
        with gpu.gpu_session(reservation):
            raise AssertionError("Impossible sans accord")
