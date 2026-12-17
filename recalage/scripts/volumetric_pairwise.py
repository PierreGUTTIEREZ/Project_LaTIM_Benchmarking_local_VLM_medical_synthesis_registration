"""Exploratory comparison of two registration overlays with swapped panel positions."""

import argparse
import time
from pathlib import Path

from PIL import Image

from common import read_json, sha256, write_json
from judges import api, validate
from volumetric import MEDGEMMA, OllamaSeries

PROMPT = (
    "Each image contains two registration candidates side by side, at the same axial level. "
    "The left panel is candidate A in every image, the right panel is candidate B. "
    "Within each panel, red is the fixed CT and cyan is the registered CT. "
    "Across all supplied views, which candidate aligns the corresponding structures better? "
    "Use score 0 for A, 100 for B, or 50 if indistinguishable. "
    'Return only JSON with score and a reason of at most 240 characters.'
)


def prepare(campaign, out):
    manifest = read_json(campaign / "manifest.json")
    index = {(r["patient"], r["variant"]): r["images"] for r in manifest["records"]
             if r["format"] == "axial16" and r["task"] == "alignment"}
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for patient in range(1, 11):
        ref, early = (index[(patient, v)] for v in ("reference", "bspline_early"))
        for side, (left, right) in [("left", (ref, early)), ("right", (early, ref))]:
            files = {}
            for level, (a, b) in enumerate(zip(left, right, strict=True)):
                source_a, source_b = (campaign / "images" / x for x in (a, b))
                assert sha256(source_a) == manifest["image_sha256"][a]
                assert sha256(source_b) == manifest["image_sha256"][b]
                with Image.open(source_a) as tile_a, Image.open(source_b) as tile_b:
                    assert tile_a.size == tile_b.size == (320, 320)
                    merged = Image.new("RGB", (644, 320))
                    merged.paste(tile_a, (0, 0))
                    merged.paste(tile_b, (324, 0))
                    name = f"case{patient:02}-{side}-{level:02}.png"
                    merged.save(out / name)
                    files[name] = sha256(out / name)
            records.append({"patient": patient, "reference_side": side, "images": files})
    write_json(out / "inputs.json", {"prompt": PROMPT, "records": records})


def run(campaign, out):
    expected = read_json(campaign / "judgments/medgemma15/frozen.json")["model"]["digest"]
    assert any(m["name"].lower() == MEDGEMMA.lower() and m["digest"] == expected for m in api("tags")["models"])
    if api("ps")["models"]:
        raise RuntimeError("Ollama already holds a model")
    inputs = read_json(out / "inputs.json")
    judge = OllamaSeries(MEDGEMMA)
    try:
        for row in inputs["records"]:
            p, side = row["patient"], row["reference_side"]
            path = out / f"case{p:02}-{side}.json"
            if path.exists():
                continue
            files = [out / f for f in row["images"]]
            assert all(sha256(file) == row["images"][file.name] for file in files)
            started = time.monotonic()
            raw, meta = judge.judge(files, inputs["prompt"])
            if len(api("ps")["models"]) != 1:
                raise RuntimeError("Unexpected Ollama placement")
            result = {"patient": p, "reference_side": side, "raw": raw, "metadata": meta,
                      "seconds": time.monotonic() - started}
            try:
                value = validate(raw)
                if value["score"] not in (0, 50, 100):
                    raise ValueError("Expected a choice of A, B or tie")
                result.update(status="ok", **value)
            except ValueError as exc:
                result.update(status="error", error=str(exc))
            write_json(path, result)
            print(f"case{p:02} {side} {result['status']}", flush=True)
    finally:
        judge.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("stage", choices=("prepare", "run"))
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else run)(args.campaign, args.campaign / "pairwise-medgemma")
