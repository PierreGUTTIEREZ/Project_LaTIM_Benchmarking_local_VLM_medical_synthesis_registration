import json

import numpy as np
import pytest
from PIL import Image

from common import digest, read_json, sha256, write_json
from embedding_benchmark import row_path, write_map
from scripts.embedding_encoder import JUDGE_DIGEST
from scripts.embedding_report import report
from scripts.embedding_scores import ImageCache, patch_scores, patch_support, score_series


def test_masked_patches_keep_hu_baseline_when_vector_is_invalid():
    fixed = np.arange(16, dtype=np.float32).reshape(4, 4)
    moved = -fixed
    roi = np.ones(fixed.shape, dtype=bool)
    roi[2:, 2:] = False
    first = np.ones((2, 2, 2), dtype=np.float32)
    second = first.copy()
    second[0, 1] = 0
    support = patch_support(roi, (2, 2), .5)
    cosine, ncc, mae = patch_scores(first, second, roi, fixed, moved, support)

    np.testing.assert_array_equal(support[2], [[True, True], [True, False]])
    np.testing.assert_allclose(cosine, [[1, np.nan], [1, np.nan]])
    np.testing.assert_allclose(ncc, [[-1, -1], [-1, np.nan]])
    assert mae[0, 0] == pytest.approx(5)
    assert np.isnan(mae[1, 1])


def test_image_identity_cache_and_empty_patch_support():
    class Encoder:
        provenance = dict(shape=[2, 2, 2])

        def encode(self, images):
            assert len(images) == 1
            return np.ones((1, 2, 2, 2), dtype=np.float32)

    image = Image.new("RGB", (4, 4))
    hu = np.arange(16).reshape(4, 4)
    mask = np.ones((4, 4), dtype=bool)
    sparse = np.zeros_like(mask)
    sparse[0, 0] = True
    common = dict(reference=image, candidate=image.copy(), reference_hu=hu, candidate_hu=hu,
                  fold_hit=False, jac_negative=None)
    slices = [dict(index=i, position_mm=2 * i, roi=m, native_roi_voxels=int(m.sum()), **common)
              for i, m in enumerate((mask, mask, sparse))]
    result, example = score_series(slices, {"indices": [0, 1, 2]}, ImageCache(Encoder(), 1024), 2, .5)
    assert result["encoded_images"] == 1 and result["cache_hits"] == 3
    assert result["usable_slices"] == 2 and result["roi_slices"] == 3
    assert result["eligible_patches"] == result["valid_patches"] == 8
    assert result["cosine_distance"] == pytest.approx(0, abs=1e-6)
    assert result["ncc"] == pytest.approx(1) and result["mae_hu"] == 0
    assert example["jac_negative"].shape == mask.shape


@pytest.mark.parametrize("model", ["qwen", "gemma"])
def test_report_checks_manifest_and_joins_complete_notes_only(tmp_path, model):
    manifest_path = tmp_path / "manifest.json"
    vlm = tmp_path / "vlm"
    folder = tmp_path / "embeddings"
    output = tmp_path / "report"
    positions = [0, 3, 5]
    common = dict(case=1, partition="pilot", orientation="axial", indices=positions)
    variants = [("a", 1., 90, .95), ("b", 2., 80, .90), ("c", 3., 70, .91)]
    manifest = [dict(id=variant, variant=variant, **common, task="alignment", layout="fusion",
                     mosaic=True, center=None, window="gris_historique", site=None, blocks=["core"],
                     reference=[dict(tre=tre)]) for variant, tre, *_ in variants]
    write_json(manifest_path, dict(rows=manifest))
    fingerprint = sha256(manifest_path)
    if model == "qwen":
        entry = dict(modes=["off"], model_digest=JUDGE_DIGEST)
        provenance = dict(judge_digest=JUDGE_DIGEST)
    else:
        files = [dict(name="text.gguf", sha256="text"), dict(name="vision.gguf", sha256="vision")]
        entry = dict(modes=["off"], weight="text.gguf", projection="vision.gguf", manifest=dict(files=files))
        provenance = dict(model=model, judge_assets=dict(weight="text", projection="vision"))
    write_json(vlm / "run.json", dict(manifest_sha256=fingerprint, freeze_sha256="frozen", partition="pilot",
                                     blocks=["core"], inventory={model: entry}))
    journal = [dict(requested_mode="off", effective_mode="off", input=variant, model=model,
                    status="ok", answer=dict(score=note), wall_seconds=.1)
               for variant, _, note, _ in variants]
    (vlm / f"{model}.jsonl").write_bytes(("".join(json.dumps(r) + "\n" for r in journal) + '{"partial":').encode())
    protocol = dict(rules=dict(cosine_tie=1e-5, ncc_tie=1e-5), encoder=provenance)
    run = dict(partition="pilot", manifest_sha256=fingerprint, protocol=protocol,
               series_ids=[variant for variant, *_ in variants])
    write_json(folder / "run.json", run)
    mask = np.ones((4, 4), dtype=bool)
    for variant, tre, _, cosine in variants:
        spec = dict(series_id=variant, row_id=variant, variant=variant, **common, experiment="alignment",
                    format="mosaic3", vlm_layout="fusion", site=None, tre=tre)
        row = dict(**spec, ncc=cosine, cosine_similarity=cosine, cosine_distance=1 - cosine,
                   status="ok", encoded_images=1, encoded_sha256=[variant], encode_seconds=.05,
                   cache_hits=1, wall_seconds=.1, run_sha256=digest(run))
        path = row_path(folder, spec)
        row["map_file"], row["map_sha256"] = write_map(folder, path.stem, dict(
            reference=mask * 200, candidate=mask * 180, distance=np.full((2, 2), 1 - cosine),
            eligible=np.ones((2, 2), dtype=bool), roi=mask, jac_negative=~mask, index=3,
        ))
        row["row_sha256"] = digest(row)
        write_json(path, row)

    summary = report(folder, manifest_path, vlm, output, None)
    assert summary["scores"] == {"ok": 3}
    assert summary["judgments"] == {"ok": 3}
    audit = read_json(output / "bilan.json")
    assert audit["vlm_snapshot"]["trailing_bytes"] == len('{"partial":')
    assert audit["vlm_snapshot"]["model"] == model
    cosine = next(row for row in audit["alignment"] if row["scope"] == "matched"
                  and row["method"] == "cosine_similarity")
    assert (cosine["correct"], cosine["inverted"], cosine["missing"]) == (2, 1, 0)
    assert (output / "comparaisons.pdf").read_bytes().startswith(b"%PDF")

    write_json(manifest_path, dict(rows=manifest[:-1]))
    with pytest.raises(ValueError, match="manifeste du rapport"):
        report(folder, manifest_path, vlm, output, None)
