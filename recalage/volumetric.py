"""Prepare and judge the volumetric DIR-Lab comparison on the authorized station."""

import argparse
import base64
import os
import random
import signal
import subprocess
import time
import urllib.error
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont

from common import config, digest, read_json, sha256, write_json
from geometry import jacobian, tre, warp
from judges import PROMPTS, SCHEMA, TencentJudge, api, validate
from render import mosaic, panel

BASE = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32")).expanduser()
VARIANTS = ("identity", "bspline_early", "reference", "rigid_control", "fold")
FORMATS = ("mosaic3", "axial16", "axial16_shuffled")
EXTRA = "axial3"
MEDGEMMA = "hf.co/unsloth/medgemma-1.5-4b-it-GGUF:Q8_0"
TENCENT_REVISION = "6b44a45873b4bbc7dca383922504430dc60eca23"
MODELS = {"medgemma15": MEDGEMMA, "qwen": "qwen3.8:27b", "tencent": "tencent/WeVisOne-VL-4B"}
OPTIONS = {"temperature": 0, "seed": 32, "num_ctx": 16384, "num_predict": 192}
NEUTRAL_PROMPTS = {k: p.replace("This mosaic shows", "The supplied views show") for k, p in PROMPTS.items()}


def source_image(patient, variant, fixed, folder):
    case = f"case{patient:02d}"
    supplement = BASE / "runs/supplement-20261106"
    if variant != "reference" or patient > 2:
        source = (folder if variant != "reference" else supplement / "bank" / case) / variant
        record = read_json(source / "result.json")
        path = source / "registered.nii.gz"
        fingerprint = sha256(path)
        if fingerprint != record["artifacts"][path.name]:
            raise ValueError(f"Unexpected source hash: {case}/{variant}")
        return sitk.ReadImage(str(path)), record["metrics"], fingerprint

    high = supplement / "development" / "ncc_masked" / case / "forward.nii.gz"
    field = sitk.Resample(sitk.ReadImage(str(high)), fixed)
    u = sitk.GetArrayViewFromImage(field)
    points = BASE / "data/prepared" / case
    pf, pm = (np.load(points / f"{role}_points.npy") for role in ("fixed", "moving"))
    errors = tre(u, fixed, pf, pm)
    if not np.isclose(errors.mean(), {1: 1.0060, 2: 1.0095}[patient], atol=0.0001):
        raise ValueError(f"Unexpected pilot reference TRE: {patient} {errors.mean()}")
    registered = warp(sitk.ReadImage(str(folder / "moving.nii.gz")), u, fixed)
    folds = (jacobian(u, fixed) <= 0).mean()
    return registered, {"tre_mean_mm": errors.mean(), "tre_p95_mm": np.quantile(errors, .95),
                        "fold_fraction": folds}, sha256(high)


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    cfg = config()["render"]
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        return
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    records, fingerprints = [], {}

    def save(name, image):
        image.save(images / name)
        fingerprints[name] = sha256(images / name)
        return name

    for patient in range(1, 11):
        folder = BASE / "runs/bank-v1" / f"case{patient:02d}"
        fixed = sitk.ReadImage(str(folder / "fixed.nii.gz"))
        f = sitk.GetArrayViewFromImage(fixed)
        z = np.rint(np.linspace(0, f.shape[0] - 1, 16)).astype(int).tolist()
        permutation = random.Random(32 + patient).sample(range(16), 16)
        if len(set(z)) != 16 or permutation == list(range(16)):
            raise ValueError(f"Invalid sampling for case {patient}")
        for variant in VARIANTS:
            registered, metrics, source_hash = source_image(patient, variant, fixed, folder)
            if not fixed.IsSameImageGeometryAs(registered):
                raise ValueError(f"Geometry differs: {patient}/{variant}")
            r = sitk.GetArrayViewFromImage(registered)
            for task in NEUTRAL_PROMPTS:
                name = digest([patient, variant, task])[:16]
                spacing = fixed.GetSpacing()
                old = mosaic(f, r, spacing, task, "axial", cfg)
                old_file = save(f"{name}-m.png", old)
                n = cfg["panel_px"]
                series = []
                for i, index in enumerate(z):
                    fraction = index / (f.shape[0] - 1)
                    rp = panel(r, 0, fraction, spacing, cfg)
                    fp = panel(f, 0, fraction, spacing, cfg) if task == "alignment" else rp
                    series.append(save(f"{name}-{i:02d}.png", Image.fromarray(np.stack([fp, rp, rp], axis=-1))))
                formats = {"mosaic3": [old_file], "axial16": series,
                           "axial16_shuffled": [series[i] for i in permutation]}
                if task == "alignment" and variant in ("reference", "bspline_early"):
                    formats[EXTRA] = [save(f"{name}-m{i}.png", old.crop((i*n, 0, (i+1)*n, n))) for i in range(3)]
                for layout, files in formats.items():
                    records.append(dict(id=f"{name}-{layout}", patient=patient, variant=variant,
                                        task=task, format=layout, images=files, z=z,
                                        permutation=permutation, source_sha256=source_hash,
                                        **{k: float(metrics[k]) for k in ("tre_mean_mm", "tre_p95_mm", "fold_fraction")}))
        print(f"Prepared case {patient}", flush=True)
    write_json(manifest_path, {"records": records, "image_sha256": fingerprints,
                               "prompts": NEUTRAL_PROMPTS, "render": cfg, "seed": 32})


class OllamaSeries:
    def __init__(self, model):
        self.model = model
        self.loaded = False

    def judge(self, images, prompt):
        self.loaded = True
        response = api("chat", {"model": self.model, "stream": False, "format": SCHEMA,
                               "think": False, "keep_alive": "5m", "options": OPTIONS,
                               "messages": [{"role": "user", "content": prompt,
                                             "images": [base64.b64encode(p.read_bytes()).decode() for p in images]}]}, timeout=150)
        return response["message"]["content"], {k: response[k] for k in
                 ("prompt_eval_count", "eval_count", "done_reason", "load_duration") if k in response}

    def close(self):
        if self.loaded:
            api("generate", {"model": self.model, "keep_alive": 0}, timeout=40)


class TencentSeries(TencentJudge):
    def judge(self, images, prompt):
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_transformers_prefix_allowed_tokens_fn,
        )

        content = []
        for path in images:
            with Image.open(path) as image:
                content.append({"type": "image", "image": image.convert("RGB")})
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to("cuda:0")
        encoded = len(inputs["image_grid_thw"])
        length = inputs["input_ids"].shape[1]
        if encoded != len(images) or length + OPTIONS["num_predict"] > OPTIONS["num_ctx"]:
            raise ValueError(f"Invalid visual context: {encoded} images / {length} tokens")
        prefix = build_transformers_prefix_allowed_tokens_fn(self.tokenizer_data, JsonSchemaParser(SCHEMA))
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=OPTIONS["num_predict"],
                                         prefix_allowed_tokens_fn=prefix)
        generated = output[:, length:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0], {
            "images_encoded": encoded, "prompt_eval_count": length, "eval_count": generated.shape[1]}


def probe(judge, out):
    """Compare one image with two 16-image sequences whose tails differ."""
    folder = out / "synthetic"
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 140)
    paths = {}
    for number in [*range(10, 25), 47, 83]:
        image = Image.new("RGB", (320, 320), "white")
        ImageDraw.Draw(image).text((160, 160), str(number), fill="black", anchor="mm", font=font)
        path = folder / f"{number}.png"
        image.save(path)
        paths[number] = path
    prompt = 'Read the large number in the LAST attached image. Set score to that number. Return only JSON with score and reason.'
    prefix = [paths[i] for i in range(10, 25)]
    results = []
    for files, number in [([paths[47]], 47), (prefix + [paths[47]], 47), (prefix + [paths[83]], 83)]:
        raw, meta = judge.judge(files, prompt)
        try:
            output = validate(raw)
        except ValueError:
            output = None
        results.append(dict(expected=number, sent=len(files), output=output, **meta))
    if "images_encoded" in results[1]:
        encoded = all(r["images_encoded"] == r["sent"] for r in results)
    else:
        # A one-image baseline and two 16-image calls distinguish packing from
        # context truncation. Token accounting and ordinal reading are separate checks.
        tokens = [r.get("prompt_eval_count", 0) for r in results]
        encoded = 15 * 64 <= tokens[1] - tokens[0] and tokens[1] == tokens[2]
    within_context = all(0 < r["prompt_eval_count"] < OPTIONS["num_ctx"] - OPTIONS["num_predict"] for r in results)
    correct = sum(r["output"] is not None and r["output"]["score"] == r["expected"] for r in results[1:])
    return {"passed": bool(encoded and within_context), "correct_last_image": correct, "requests": results}


def run(out, key, stage):
    manifest = read_json(out / "manifest.json")
    folder = out / "judgments" / key
    folder.mkdir(parents=True, exist_ok=True)
    model = MODELS[key]
    installed = api("tags")["models"]
    if key != "tencent":
        match = next((m for m in installed if m["name"].lower() == model.lower()), None)
        if match is None:
            raise ValueError(f"Missing Ollama model {model}")
        info = {"model": model, "engine": "ollama", "version": api("version"),
                "digest": match["digest"], "details": match["details"]}
        if "vision" not in api("show", {"model": model}).get("capabilities", []):
            raise ValueError(f"Model has no vision capability: {model}")
    else:
        snapshot = BASE / "cache/huggingface/hub/models--tencent--WeVisOne-VL-4B/snapshots" / TENCENT_REVISION
        info = {"model": model, "engine": "transformers", "dtype": "bfloat16", "revision": TENCENT_REVISION}
    spec = {"manifest_sha256": sha256(out / "manifest.json"), "code_sha256": sha256(__file__),
            "model": info, "options": OPTIONS, "primary_formats": FORMATS}
    path = folder / "frozen.json"
    if path.exists() and digest(read_json(path)) != digest(spec):
        raise ValueError("Frozen configuration changed")
    write_json(path, spec)
    if api("ps")["models"]:
        raise RuntimeError("Ollama already holds a model before this stage")
    technical = folder / "probe.json"
    rows = [r for r in manifest["records"] if
            (r["format"] == EXTRA if stage == "extra" else r["format"] in FORMATS and
             (r["patient"] <= 2 if stage == "pilot" else r["patient"] > 2))]
    random.Random(32).shuffle(rows)
    rows = [r for r in rows if not (folder / f"{r['id']}.json").exists()]
    if not rows:
        return
    for name in {name for r in rows for name in r["images"]}:
        if sha256(out / "images" / name) != manifest["image_sha256"][name]:
            raise ValueError(f"Changed rendered image: {name}")
    with (folder / f"{stage}-gpu-{time.time_ns()}.csv").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "--loop-ms=250"], stdout=log)
        judge = None
        try:
            judge = TencentSeries(str(snapshot)) if key == "tencent" else OllamaSeries(model)
            checked = probe(judge, out)
            write_json(technical if stage == "pilot" else folder / f"{stage}-warmup.json", checked)
            if not checked["passed"]:
                raise ValueError("Synthetic multi-image probe failed")
            if key != "tencent":
                placement = api("ps")["models"]
                if len(placement) != 1 or placement[0]["size_vram"] != placement[0]["size"]:
                    raise ValueError("Ollama model did not fully fit on GPU")
                write_json(folder / "placement.json", placement)
            for i, row in enumerate(rows, 1):
                files = [out / "images" / name for name in row["images"]]
                started = time.monotonic()
                result = {"id": row["id"], "model": key, "spec_sha256": digest(spec), "raw": None}
                try:
                    for attempt in range(2):
                        try:
                            raw, meta = judge.judge(files, manifest["prompts"][row["task"]])
                            break
                        except urllib.error.HTTPError as exc:
                            if attempt or exc.code not in {500, 502, 503, 504}:
                                raise
                    result.update(raw=raw, metadata=meta, attempts=attempt + 1)
                    result.update(status="ok", **validate(raw))
                except (ValueError, urllib.error.HTTPError, TimeoutError) as exc:
                    result.update(status="error", error=str(exc))
                result["seconds"] = time.monotonic() - started
                write_json(folder / f"{row['id']}.json", result)
                if i % 10 == 0 or i == len(rows):
                    print(f"{key} {stage} {i}/{len(rows)}", flush=True)
        finally:
            try:
                if judge is not None:
                    judge.close()
            finally:
                monitor.terminate()
                monitor.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("prepare", "pilot", "extension", "extra"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    if args.stage == "prepare":
        prepare(args.out)
    else:
        if args.model is None:
            parser.error("--model required")
        run(args.out, args.model, args.stage)
