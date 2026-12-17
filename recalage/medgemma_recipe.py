"""Paired pilot of Google's CT input recipe on DIR-Lab cases 1–2."""

import argparse
import base64
import io
import random
import signal
import statistics
import time
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import SimpleITK as sitk
from PIL import Image

from common import digest, read_json, sha256, write_json
from judges import SCHEMA, api, validate
from volumetric import BASE, MEDGEMMA, NEUTRAL_PROMPTS, OPTIONS, VARIANTS, source_image

WINDOWS = ((-1024, 1024), (-135, 215), (0, 80))
OLD = BASE / "runs/volumetric-20261112"
SETTINGS = {**OPTIONS, "num_ctx": 32768}
FORMATS = {
    "plausibility": ("gray16", "rgb16", "rgb16_tags", "rgb85_tags"),
    "alignment": ("overlay16", "overlay16_tags", "rgb_pairs16_tags"),
}
PAIRS_PROMPT = (
    "The supplied views are labeled FIXED and REGISTERED. Two images with the same SLICE number "
    "are axial sections at the same location. Rate only geometric alignment of corresponding "
    "vessels, airways, lung boundaries, diaphragm and chest wall. Give an integer score from "
    "0 (gross mismatch) to 100 (no visible geometric mismatch) and a reason based on visible evidence. "
    'Return only JSON with keys "score" and "reason". Keep reason at most 240 characters.'
)


def render_rgb(array, indices, stem, out):
    images = {}
    for z in indices:
        hu = array[z].astype(np.float32)
        rgb = np.stack([np.rint(255 * np.clip((hu - a) / (b - a), 0, 1)) for a, b in WINDOWS], -1).astype(np.uint8)
        path = out / f"{stem}-{z:03d}.jpg"
        Image.fromarray(rgb).resize((896, 896), Image.Resampling.BICUBIC).save(path)
        images[z] = str(path)
    return images


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    images = out / "rgb"
    images.mkdir(parents=True, exist_ok=True)
    source = read_json(OLD / "manifest.json")
    old = {(r["patient"], r["variant"], r["task"]): r for r in source["records"] if r["format"] == "axial16"}
    fingerprints, rows = {}, []
    for patient in (1, 2):
        folder = BASE / "runs/bank-v1" / f"case{patient:02d}"
        fixed = sitk.ReadImage(str(folder / "fixed.nii.gz"))
        fixed_array = sitk.GetArrayViewFromImage(fixed)
        n = fixed_array.shape[0]
        sparse = np.rint(np.linspace(0, n - 1, 16)).astype(int).tolist()
        dense = np.rint(np.linspace(0, n - 1, min(n, 85))).astype(int).tolist()
        assert len(set(dense)) == len(dense) and len(set(sparse)) == 16
        fixed_rgb = render_rgb(fixed_array, sparse, f"p{patient}-fixed", images)
        for variant in VARIANTS:
            reg, metrics, source_hash = source_image(patient, variant, fixed, folder)
            assert fixed.IsSameImageGeometryAs(reg)
            rgb = render_rgb(sitk.GetArrayViewFromImage(reg), sorted(set(dense + sparse)),
                             f"p{patient}-{variant}", images)
            for task, formats in FORMATS.items():
                previous = old[(patient, variant, task)]
                assert sparse == previous["z"] and source_hash == previous["source_sha256"]
                historical = [str(OLD / "images" / p) for p in previous["images"]]
                for path, name in zip(historical, previous["images"], strict=True):
                    assert sha256(path) == source["image_sha256"][name]
                for f in formats:
                    if f in {"gray16", "overlay16", "overlay16_tags"}:
                        files = historical
                    elif f == "rgb_pairs16_tags":
                        files = [path for z in sparse for path in (fixed_rgb[z], rgb[z])]
                    else:
                        files = [rgb[z] for z in (dense if f == "rgb85_tags" else sparse)]
                    for path in set(files) - fingerprints.keys():
                        fingerprints[path] = sha256(path)
                    rows.append(dict(id=f"p{patient}-{variant}-{f}", patient=patient, variant=variant,
                                     task=task, format=f, images=files, tre=float(metrics["tre_mean_mm"])))
        print(f"Prepared case {patient}: {n} slices, {len(dense)} in full sequence", flush=True)
    assert len(rows) == 70
    write_json(out / "manifest.json", dict(rows=rows, sha256=fingerprints, windows=WINDOWS,
                                         prompts=NEUTRAL_PROMPTS, pair_prompt=PAIRS_PROMPT))


def prompt_for(row):
    f, n = row["format"], len(row["images"])
    if f == "rgb_pairs16_tags":
        return "".join(f"[img]\nSLICE {i} FIXED\n[img]\nSLICE {i} REGISTERED\n" for i in range(1, n//2+1)) + PAIRS_PROMPT
    question = NEUTRAL_PROMPTS[row["task"]]
    if f.endswith("_tags"):
        return "".join(f"[img]\nSLICE {i}\n" for i in range(1, n+1)) + question
    return question


def payload(prompt, images):
    return {"model": MEDGEMMA, "format": SCHEMA, "stream": False, "think": False, "keep_alive": "5m",
            "options": SETTINGS, "messages": [{"role": "user", "content": prompt, "images": images}]}


def check_interleaving(out):
    image = io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(image, format="PNG")
    blue = base64.b64encode(image.getvalue()).decode()
    image.seek(0)
    image.truncate()
    Image.new("RGB", (64, 64), "red").save(image, format="PNG")
    red = base64.b64encode(image.getvalue()).decode()
    rendered = {}
    for count, layout in ((16, "rgb16_tags"), (32, "rgb_pairs16_tags"), (85, "rgb85_tags")):
        example = {"images": [blue] * count, "format": layout, "task": "plausibility"}
        formatted = prompt_for(example)
        request = payload(formatted, example["images"])
        response = api("chat", {**request, "_debug_render_only": True}, timeout=60)["_debug_info"]
        for i in range(count):
            formatted = formatted.replace("[img]", f"[img-{i}]", 1)
        if response["image_count"] != count or formatted not in response["rendered_template"]:
            raise ValueError(f"Interleaving was altered for {layout}")
        rendered[layout] = response
    write_json(out / "interleaving.json", rendered)
    question = 'Set score to 1 if the image immediately before SLICE 2 is blue, or 2 if red. Return only JSON.'
    prompt = "[img]\nSLICE 1\n[img]\nSLICE 2\n" + question
    checks = []
    for imgs, expected in (([blue, red], 2), ([red, blue], 1)):
        response = api("chat", payload(prompt, imgs), timeout=60)
        checks.append(dict(expected=expected, score=validate(response["message"]["content"])["score"],
                           tokens=response["prompt_eval_count"]))
    write_json(out / "probe.json", checks)


def run(out):
    manifest = read_json(out / "manifest.json")
    model = next(m for m in api("tags")["models"] if m["name"].lower() == MEDGEMMA.lower())
    previous = read_json(OLD / "judgments/medgemma15/frozen.json")["model"]
    if model["digest"] != previous["digest"]:
        raise ValueError("Different model weights")
    spec = {"model": model["digest"], "manifest": sha256(out / "manifest.json"), "options": SETTINGS,
            "code": sha256(__file__), "ollama": api("version")}
    path = out / "frozen.json"
    if path.exists() and read_json(path) != spec:
        raise ValueError("Campaign configuration changed")
    write_json(path, spec)
    if api("ps")["models"]:
        raise RuntimeError("Ollama is already in use")
    rows = manifest["rows"].copy()
    random.Random(32).shuffle(rows)
    try:
        check_interleaving(out)
        for i, row in enumerate(rows, 1):
            path = out / "judgments" / (row["id"] + ".json")
            if path.exists():
                continue
            files = row["images"]
            assert all(sha256(p) == manifest["sha256"][p] for p in files)
            prompt = prompt_for(row)
            assert prompt.count("[img]") == (len(files) if row["format"].endswith("_tags") else 0)
            images = [base64.b64encode(Path(p).read_bytes()).decode() for p in files]
            started = time.monotonic()
            record = {"id": row["id"], "spec": digest(spec)}
            try:
                response = api("chat", payload(prompt, images), timeout=180)
                tokens = response["prompt_eval_count"]
                record.update(raw=response["message"]["content"], tokens=tokens)
                if not 250*len(files) <= tokens < SETTINGS["num_ctx"] - SETTINGS["num_predict"]:
                    raise ValueError(f"Unexpected token count {tokens} for {len(files)} images")
                record.update(status="ok", **validate(record["raw"]))
            except (HTTPError, TimeoutError, ValueError) as exc:
                record.update(status="error", error=str(exc))
            record["seconds"] = time.monotonic() - started
            write_json(path, record)
            print(f"{i}/{len(rows)} {row['id']} {record['status']}", flush=True)
    finally:
        api("generate", {"model": MEDGEMMA, "keep_alive": 0}, timeout=45)


def report(out):
    manifest = read_json(out / "manifest.json")
    spec = read_json(out / "frozen.json")
    assert spec["manifest"] == sha256(out / "manifest.json")
    previous = read_json(OLD / "manifest.json")
    prior = {(r["patient"], r["variant"], r["task"]): r["id"] for r in previous["records"] if r["format"] == "axial16"}
    scores, records = {}, {}
    for row in manifest["rows"]:
        path = out / "judgments" / (row["id"] + ".json")
        if path.exists():
            record = read_json(path)
            assert record["id"] == row["id"] and record["spec"] == digest(spec)
            key = (row["patient"], row["format"], row["variant"])
            records[key] = record
            if record["status"] == "ok":
                scores[key] = validate(record["raw"])["score"]
                assert scores[key] == record["score"]
    lines = ["# MedGemma 1.5 · Pilote avec la préparation CT de Google", "",
             "Cas DIR-Lab 1 et 2. Même conversion MedGemma 1.5 4B Q8_0 que le benchmark volumique, dans Ollama, avec un contexte de 32 768 jetons. Les rendus historiques sont rejoués dans ce même contexte. Les notes et les tâches restent celles du projet.", "",
             "La recette testée pour la plausibilité utilise les fenêtres HU RGB `[-1024,1024]`, `[-135,215]`, `[0,80]`, un redimensionnement à 896 × 896, le JPEG du notebook et les repères intercalés. La série de 16 garde les hauteurs historiques. La série de 85 applique le plafond publié de Google. Pour l’alignement, l’essai RGB montre deux images par hauteur avec les rôles FIXED et REGISTERED. C’est une adaptation propre au projet.", "",
             "[Rapport Google](https://arxiv.org/html/2604.05081v1#S2.SS3.SSS1) · [Notebook Google](https://github.com/Google-Health/medgemma/blob/main/notebooks/high_dimensional_ct_hugging_face.ipynb)", "",
             f"**{len(scores)}/70** réponses valides. {len(records) - len(scores)} invalides et {70 - len(records)} absentes.", "",
             "| Tâche | Format | Cas | Sans recalage | B-spline précoce | Référence | Translation | Plis |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task, formats in FORMATS.items():
        for f in formats:
            for p in (1, 2):
                values = [str(scores.get((p, f, v), "—")) for v in VARIANTS]
                lines.append(f"| {task} | `{f}` | {p} | {' | '.join(values)} |")
    lines.extend(["", "| Format | Réponses valides | Jetons min–max | Latence médiane (s) |", "| --- | ---: | ---: | ---: |"])
    for f in (*FORMATS["plausibility"], *FORMATS["alignment"]):
        valid = [r for (p, fmt, v), r in records.items() if fmt == f and r["status"] == "ok"]
        if valid:
            n = [r["tokens"] for r in valid]
            lines.append(f"| `{f}` | {len(valid)}/10 | {min(n)}–{max(n)} | {statistics.median(r['seconds'] for r in valid):.2f} |")
    same = []
    for (p, f, v), score in scores.items():
        if f in ("gray16", "overlay16"):
            task = "plausibility" if f == "gray16" else "alignment"
            before = read_json(OLD / "judgments/medgemma15" / (prior[(p, v, task)] + ".json"))
            same.append(score == before.get("score"))
    probe = read_json(out / "probe.json")
    rendered = read_json(out / "interleaving.json")
    assert {r["image_count"] for r in rendered.values()} == {16, 32, 85}
    lines.extend(["", f"Les rendus historiques rejoués reproduisent **{sum(same)}/{len(same)}** notes. Le rendu interne d’Ollama confirme l’alternance image/repère pour 16, 32 et 85 images. La sonde de repérage des deux images étiquetées donne **{sum(r['score']==r['expected'] for r in probe)}/2** bonnes réponses.", "",
                  "Sur deux patients, les résultats sont descriptifs. `rgb16` et `rgb16_tags` isolent les repères textuels sur les mêmes images. `rgb16_tags` et `rgb85_tags` comparent deux densités avec le même fenêtrage et la même question. `rgb_pairs16_tags` modifie aussi la présentation de la paire et le prompt.", "",
                  f"Manifeste et sorties brutes sur la station dans `{out}`. Modèle Ollama `{spec['model']}`.", ""])
    (out / "RESTITUTION_RECETTE_MEDGEMMA.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("prepare", "run", "report"))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    {"prepare": prepare, "run": run, "report": report}[args.stage](args.out)
