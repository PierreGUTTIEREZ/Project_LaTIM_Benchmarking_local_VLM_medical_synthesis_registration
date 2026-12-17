"""Regression checks for the final campaign's image semantics and replay contract."""

from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

import final_engine
from common import read_json, write_json

nib = pytest.importorskip(
    "nibabel", reason="nibabel is provided by the station's pTVreg environment"
)

from final_inputs import det, geometry, negative, reprojection  # noqa: E402
from final_manifest import DIRLAB_DISPLAY_CODES, CaseManifest, native_panel  # noqa: E402
from final_placement import lung_positions  # noqa: E402
from final_severity import choose_strength  # noqa: E402
from gpu import check_deadline, reservation_end  # noqa: E402


def test_open_ended_reservation_requires_explicit_final_agreement():
    now = datetime.now(timezone.utc)
    record = dict(
        enabled=True,
        agreement="Accord explicite pour la campagne continue",
        group="groupe32",
        start=now.isoformat(),
        end=None,
        shared_lock_adopted=False,
        operator_authorized=True,
        scope="final",
    )
    assert reservation_end(record, "final", now) is None
    check_deadline(None)
    with pytest.raises(RuntimeError):
        reservation_end({**record, "operator_authorized": False}, "final", now)
    with pytest.raises(RuntimeError):
        reservation_end(record, "pilot", now)
    end = now + timedelta(minutes=60)
    assert reservation_end({**record, "end": end.isoformat()}, "final", now) == end


def test_native_orientation_and_rgb_channel_permutation():
    samples = np.linspace(-1024.0, 1100.0, 6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10)
    geom = geometry(nib.Nifti1Image(samples, np.diag([-1.0, -1.0, 2.5, 1.0])))
    for orientation, src in [("axial", [8, 6]), ("coronal", [10, 6])]:
        original, source = native_panel(samples, geom, orientation, 2, "rgb_google")
        swapped, _ = native_panel(samples, geom, orientation, 2, "rgb_google_rb")
        gray, _ = native_panel(samples, geom, orientation, 2, "gris_large_google")
        assert source == src
        assert np.array_equal(np.asarray(original)[..., ::-1], swapped)
        assert np.array_equal(gray.getchannel("R"), gray.getchannel("B"))
        assert np.array_equal(original.getchannel("R"), gray.getchannel("R"))


def test_jacobian_and_native_replay():
    x, y, z = np.indices((12, 13, 19), dtype=np.float32)
    flow = np.zeros(x.shape + (3,), np.float32)
    assert np.all(det(flow) == 1)
    source = x + 2 * y + 3 * z
    assert np.array_equal(reprojection(source, flow), source)
    flow[..., 0] = -2 * x
    mask = np.ones(x.shape, bool)
    folds, zeros = negative(flow, mask)
    assert folds.all() and not zeros


def test_dirlab_render_uses_documented_anatomical_axes():
    samples = np.zeros((32, 32, 32), dtype=np.float32) - 1000
    samples[:8, :8, :8] = 200  # right, anterior, superior
    geom = geometry(nib.Nifti1Image(samples, np.diag([-1.0, -1.0, 1.0, 1.0])))
    corrected = {**geom, "display_codes": DIRLAB_DISPLAY_CODES}
    for orientation in ("axial", "coronal"):
        old, _ = native_panel(samples, geom, orientation, 4, "gris_historique")
        new, _ = native_panel(samples, corrected, orientation, 4, "gris_historique")
        assert new.getpixel((10, 10)) == (255,) * 3
        assert new.getpixel((10, 500)) == (0,) * 3
        expected = np.asarray(old) if orientation == "axial" else np.asarray(old)[::-1]
        assert np.array_equal(new, expected)


def test_placement_samples_across_mask_gaps_and_rejects_too_few_slices():
    mask = np.zeros((8, 100, 8), dtype=bool)
    mask[:, 15:40, :] = True
    mask[:, 60:85, :] = True
    mask[0, 95, 0] = True
    positions, area, eligible = lung_positions(mask, 1)
    assert eligible == 50 and len(set(positions)) == 16
    assert positions[0] == 15 and positions[-1] == 84
    assert np.all(area[positions] == 64)
    with pytest.raises(ValueError):
        lung_positions(mask[:, :22, :], 1)


def test_stronger_compression_uses_measured_crossing_and_does_not_extrapolate():
    def measure(strength):
        return round(strength * 125) * 8

    coarse = {1.0: 1000.0, 3.0: 3000.0, 5.0: 5000.0}
    strength, achieved = choose_strength(coarse, measure, 4000, 1.0)
    assert strength > 1.0 and achieved == 4000
    assert choose_strength(coarse, measure, 6000, 1.0) is None


def test_pair_order_separate_and_repeat(tmp_path, monkeypatch):
    inputs = dict(
        case=1,
        geometry=dict(
            affine=np.eye(4).tolist(), axes={"axial": 2}, shape=[32] * 3, codes=list("RAS")
        ),
        mask_sha256="test",
        variants={
            name: dict(tre=i, hit=[[], [], []], largest_hit=[[], [], []])
            for i, name in enumerate(("a", "b"))
        },
    )

    def panel(variant, *_):
        return Image.new(
            "RGB",
            (512, 512),
            {"fixed": (90, 90, 90), "a": (20, 20, 20), "b": (40, 40, 40)}[variant],
        ), [32, 32]

    monkeypatch.setattr(CaseManifest, "panel", staticmethod(panel))
    manifest = CaseManifest(inputs, tmp_path, "series16")
    manifest.add("layout", "a", "axial", layout="separate", explicit=[7])
    manifest.add("pairwise", ("a", "b"), "axial", layout="ab", explicit=[7])
    manifest.add("pairwise", ("b", "a"), "axial", layout="ab", explicit=[7])
    first, second, third = manifest.rows.values()
    assert first["labels"] == ["SLICE 1 FIXED", "SLICE 1 REGISTERED"]
    assert second["files"][0]["sha256"] != third["files"][0]["sha256"]
    with Image.open(tmp_path / second["files"][0]["file"]) as image:
        assert image.getpixel((0, 0)) == (90, 20, 20)
        assert image.getpixel((512, 0)) == (90, 40, 40)


def test_engine_payload_and_resume(tmp_path, monkeypatch):
    cfg = dict(alias="fake", modes=["off"], engine="ollama")
    img = tmp_path / "input.png"
    Image.new("RGB", (512, 512)).save(img)
    row = dict(
        id="one",
        files=[dict(file=img.name, sha256=final_engine.sha256(img), size=[512, 512])],
        mosaic=True,
        labels=["SLICE 1"],
        prompt="Prompt",
        task="alignment",
    )
    q = tmp_path / "q"
    write_json(
        q / "qwen.qualification.json",
        dict(inventory=cfg, rows=[dict(mode="off", name="mosaic", status="ok")]),
    )
    monkeypatch.setattr(final_engine, "server", lambda *_, **_kwargs: nullcontext(None))
    calls = []

    def fake_judge(_, endpoint, body, *_args, **_kwargs):
        calls.append(body)
        return {"status": "ok", "answer": {"score": 20, "reason": "Visible offset"}}

    monkeypatch.setattr(final_engine, "judge", fake_judge)

    def run(value):
        final_engine.run_model(
            tmp_path, tmp_path, tmp_path, q, "qwen", cfg, [value], None, None, lambda: None
        )

    run(row)
    log = tmp_path / "qwen.jsonl"
    with log.open("ab") as handle:
        handle.write(b"{")
    run(row)
    assert len(calls) == 1 and read_json(log)["status"] == "ok"
    assert calls[0]["think"] is False and calls[0]["messages"][0]["content"].startswith(
        "[img]\nSLICE 1"
    )
    changed = deepcopy(row)
    changed["prompt"] = "Different prompt"
    run(changed)
    assert len(calls) == 2
    with pytest.raises(ValueError):
        final_engine.validate('{"score":true,"reason":"bad score"}', "alignment")


def test_32_density_and_role_labelled_pairs_use_separate_probes(monkeypatch):
    images, _ = final_engine.fixture(32, 512)
    labels = [f"SLICE {i} {role}" for i in range(1, 17) for role in ("FIXED", "REGISTERED")]
    row = dict(
        layout="separate",
        labels=labels,
        files=[dict(size=[512, 512])] * 32,
        mosaic=False,
        task="alignment",
        prompt="Judge alignment.",
    )
    assert final_engine.required_probe(row) == "pairs32"
    assert final_engine.required_probe({**row, "layout": "fusion"}) == "series32"
    body = final_engine.payload("gemma", {"alias": "test"}, "off", row, images)
    rendered = "\n".join(final_engine.MEDIA_MARKER + label for label in labels)
    monkeypatch.setattr(final_engine, "request", lambda *_args, **_kwargs: {"prompt": rendered})
    final_engine.render_probe("gemma", {"url": "fake"}, body, labels)
    rendered = rendered.replace("SLICE 16 REGISTERED", "SLICE 16 FIXED")
    with pytest.raises(ValueError):
        final_engine.render_probe("gemma", {"url": "fake"}, body, labels)
