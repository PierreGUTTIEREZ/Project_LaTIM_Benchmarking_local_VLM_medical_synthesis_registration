from pathlib import Path
from types import SimpleNamespace

import pytest

import gpu
import mechanistic_benchmark as job
from common import read_json, write_json
from scripts.mechanistic import shared_gpu


def test_shared_guard_allows_resident_jobs_and_preserves_a_margin(monkeypatch):
    free = iter((26000, 8000, 3900))
    clock = iter((0., 1., 2., 4.))
    monkeypatch.setattr(shared_gpu, "gpu_free_mib", lambda: next(free))
    monkeypatch.setattr(shared_gpu.time, "monotonic", lambda: next(clock))
    guard = shared_gpu.SharedVRAMGuard()
    guard.check(before_load=True)
    guard.check()
    guard.check()
    with pytest.raises(shared_gpu.SharedVRAMPressure, match="pendant l’extraction"):
        guard.check()


def test_low_free_memory_blocks_model_loading(monkeypatch):
    monkeypatch.setattr(shared_gpu, "gpu_free_mib", lambda: 11000)
    with pytest.raises(shared_gpu.SharedVRAMPressure, match="avant le chargement"):
        shared_gpu.SharedVRAMGuard().check(before_load=True)


def test_standard_reservation_stays_exclusive(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    reservation = tmp_path/"reservation.json"
    write_json(reservation,dict(lock=str(tmp_path/"gpu0.lock")))
    monkeypatch.setattr(gpu,"reservation_end",lambda *a: None)

    def occupied():
        raise RuntimeError("GPU occupé")

    monkeypatch.setattr(gpu,"require_exclusive_gpu",occupied)
    with pytest.raises(RuntimeError, match="GPU occupé"):
        with gpu.gpu_session(reservation):
            pytest.fail("La campagne exclusive a démarré")
    admissions = []
    with gpu.gpu_session(reservation,admission=lambda: admissions.append(True)):
        assert admissions == [True]


def test_shared_campaign_stops_scheduling_when_memory_drops(tmp_path, monkeypatch):
    args = SimpleNamespace(shared_gpu=True, models=["qwen","gemma"], profile_panels=8, reservation=None)
    calls = []

    def worker(_args, model, phase, *_):
        calls.append((model,phase))
        return shared_gpu.SHARED_GPU_PAUSED, Path("qwen-smoke.log")

    monkeypatch.setattr(job,"run_worker",worker)
    status = tmp_path/"campaign.json"
    assert job.run_phases(args,None,None,{"models":{}},status) == []
    assert calls == [("qwen","smoke")]
    assert "VRAM" in read_json(status)["interruption"]
