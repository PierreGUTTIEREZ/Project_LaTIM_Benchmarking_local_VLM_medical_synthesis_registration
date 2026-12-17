"""Run the DIR-Lab benchmark using native CT volumes as inputs."""

import argparse
import random
import signal
import statistics
import time
from pathlib import Path

from common import digest, read_json, sha256, write_json
from judges import SCHEMA, api, json_tokenizer_data, validate
from volumetric import BASE, VARIANTS, source_image

REVISION = "386b93e034983f6c1fc841a43833a1b6a0cd9c13"
MODEL_SHA = "655c15e59dfa1957f7d5f475b1702d689fb7107160f21256028391bb5f6e6ba5"
OLD = BASE / "runs/volumetric-20261112"
PROMPTS = {
    "plausibility": (
        "This is a single thoracic CT volume. Rate only anatomical plausibility based on "
        "visible continuity and shape of lung tissue, vessels, airways, diaphragm and chest wall. "
        "Rigid displacement alone is not an anatomical defect. Genuine disease is not automatically "
        "an artifact. Score from 0 (severe visible anatomical disruption) to 100 (no visible disruption)."
    ),
    "alignment": (
        "The two thoracic CT volumes use the same spatial grid. FIXED is the target volume. "
        "REGISTERED is the candidate volume to compare against that target. Compare corresponding "
        "vessels, airways, lung boundaries, diaphragm and chest wall across the volumes. "
        "Rate only geometric alignment. Breathing can change intensities. "
        "Score from 0 (gross mismatch) to 100 (no visible geometric mismatch)."
    ),
}
SUFFIX = ' Return only JSON with an integer "score" and a short visible "reason" of at most 240 characters.'


def prepare(out):
    import nibabel as nib
    import numpy as np
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    old = read_json(OLD / "manifest.json")
    known = {(r["patient"], r["variant"]): r for r in old["records"]
             if r["format"] == "axial16" and r["task"] == "alignment"}
    rows = []
    for p in range(1, 11):
        name = f"case{p:02d}"
        base = BASE / "runs/bank-v1" / name
        fixed_path = base / "fixed.nii.gz"
        fixed = sitk.ReadImage(str(fixed_path))
        fixed_nii = nib.load(fixed_path)
        fixed_hash = sha256(fixed_path)
        for v in VARIANTS:
            image, metrics, fingerprint = source_image(p, v, fixed, base)
            before = known[p, v]
            assert fingerprint == before["source_sha256"]
            assert abs(float(metrics["tre_mean_mm"]) - before["tre_mean_mm"]) < 1e-5
            assert fixed.IsSameImageGeometryAs(image)
            if v == "reference" and p <= 2:
                folder = out / "pilot-volumes" / name
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / "reference.nii.gz"
                sitk.WriteImage(image, str(path))
            else:
                folder = base if v != "reference" else BASE / "runs/supplement-20261106/bank" / name
                path = folder / v / "registered.nii.gz"
            candidate = nib.load(path)
            assert candidate.shape == fixed_nii.shape
            assert np.allclose(candidate.affine, fixed_nii.affine, rtol=0, atol=1e-5)
            fingerprint = sha256(path)
            for task in PROMPTS:
                files = [path] if task == "plausibility" else [fixed_path, path]
                hashes = [fingerprint] if len(files) == 1 else [fixed_hash, fingerprint]
                rows.append(dict(id=f"{name}-{v}-{task}", patient=p, variant=v, task=task,
                                 tre=before["tre_mean_mm"], fold=before["fold_fraction"],
                                 files=list(map(str, files)), hashes=hashes,
                                 grid_shape=list(fixed_nii.shape),
                                 grid_zooms=list(map(float, fixed_nii.header.get_zooms()))))
        print(f"Verified {name}", flush=True)
    assert len(rows) == len({r["id"] for r in rows}) == 100
    write_json(out / "manifest.json", dict(rows=rows, prompts={k:v+SUFFIX for k,v in PROMPTS.items()}))


def assess(out, snapshot):
    import torch
    from lmformatenforcer import JsonSchemaParser
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert not api("ps")["models"], "Ollama is already in use"
    torch.set_num_threads(2)
    manifest = read_json(out / "manifest.json")
    spec = dict(revision=REVISION, weights=MODEL_SHA, manifest=sha256(out/"manifest.json"),
                code=sha256(__file__), max_new_tokens=192, thinking=False, crop="center", dtype="bfloat16",
                decoding="JSON schema constrained")
    frozen = out / "frozen.json"
    if frozen.exists() and read_json(frozen) != spec:
        raise ValueError("Configuration has changed")
    write_json(frozen, spec)
    processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=True, local_files_only=True)
    tokenizer_data = json_tokenizer_data(processor.tokenizer)
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )
    model = AutoModelForImageTextToText.from_pretrained(snapshot, trust_remote_code=True,
        local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")

    for pilot in (True, False):
        rows = [r for r in manifest["rows"] if (r["patient"] <= 2) == pilot]
        random.Random(32).shuffle(rows)
        for i, row in enumerate(rows, 1):
            path = out / "judgments" / f"{row['id']}.json"
            if path.exists():
                continue
            assert [sha256(p) for p in row["files"]] == row["hashes"]
            task = row["task"]
            content = []
            labels = ["FIXED volume:", "REGISTERED volume:"] if task == "alignment" else ["Thoracic CT volume:"]
            for label in labels:
                content.extend([{"type": "text", "text": label}, {"type": "image"}])
            content.append({"type": "text", "text": manifest["prompts"][task]})
            prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
            start = time.monotonic()
            args = processor(text=prompt, images3d=row["files"], anatomy_region=None,
                             return_tensors="pt").to(model.device)
            assert args["image_grid_thw"].tolist() == [[24,24,24]] * len(labels)
            assert tuple(args["pixel_values"].shape) == (len(labels),1,192,192,192)
            prep = time.monotonic() - start
            torch.cuda.reset_peak_memory_stats()
            prefix = build_transformers_prefix_allowed_tokens_fn(tokenizer_data, JsonSchemaParser(SCHEMA))
            with torch.inference_mode():
                output = model.generate(**args, max_new_tokens=spec["max_new_tokens"],
                                        do_sample=False, use_cache=True, prefix_allowed_tokens_fn=prefix)
            torch.cuda.synchronize()
            latency = time.monotonic() - start
            generated = output[:,args.input_ids.shape[-1]:]
            raw = processor.batch_decode(generated,skip_special_tokens=True)[0].strip()
            record = dict(id=row["id"], spec=digest(spec), raw=raw, seconds=latency, preprocess_s=prep,
                          input_tokens=int(args.input_ids.shape[-1]), output_tokens=int(generated.shape[-1]),
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            try:
                clean = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                record.update(status="ok", **validate(clean))
            except ValueError as exc:
                record.update(status="invalid", error=str(exc))
            write_json(path, record)
            print(f"{'pilot' if pilot else 'extension'} {i}/{len(rows)} {row['id']} {record['status']}", flush=True)
            del output, generated, args
        if pilot:
            checked = [read_json(out / "judgments" / f"{r['id']}.json") for r in rows]
            if any(not any(r["status"] == "ok" and r["id"].endswith(task) for r in checked) for task in PROMPTS):
                raise ValueError("No valid score on at least one task in the pilot")


def report(out):
    manifest = read_json(out / "manifest.json")
    spec = read_json(out / "frozen.json")
    assert spec["manifest"] == sha256(out / "manifest.json") and spec["code"] == sha256(__file__)
    rows = manifest["rows"]
    records = {}
    for r in rows:
        path = out / "judgments" / f"{r['id']}.json"
        if path.exists():
            record = read_json(path)
            assert record["spec"] == digest(spec) and record["id"] == r["id"]
            records[r["patient"],r["variant"],r["task"]] = record

    def score(p, v, t):
        return records.get((p,v,t),{}).get("score")

    def gaps(t, a, b):
        pairs = [(score(p,a,t),score(p,b,t)) for p in range(3,11)]
        return [x-y for x,y in pairs if x is not None and y is not None]

    align = gaps("alignment", "reference", "bspline_early")
    folds = gaps("plausibility", "identity", "fold")
    rigid = gaps("plausibility", "identity", "rigid_control")
    coverage = {r["patient"]: [round((n-1)*s,1) for n,s in zip(r["grid_shape"],r["grid_zooms"])] for r in rows}
    assert all(next(r["tre"] for r in rows if r["patient"] == p and r["variant"] == "reference") <
               next(r["tre"] for r in rows if r["patient"] == p and r["variant"] == "bspline_early")
               for p in range(3,11))
    valid = sum(r["status"] == "ok" for r in records.values())
    lines = [
        "# Benchmark DIR-Lab · NV-Reason-CT en 3D native", "",
        f"**{valid}/100** notes valides, {len(records)-valid} réponses invalides et {100-len(records)} absentes. "
        "Cas 1–2 pour le contrôle technique, cas 3–10 pour la comparaison. La campagne réutilise les cinq variantes du benchmark à 16 coupes.", "",
        "## Méthode", "",
        "Plausibilité : un volume CT recalé. Alignement : les volumes fixe et recalé, dans le même message, avec leurs rôles indiqués. "
        "Les deux NIfTI de chaque paire ont la même grille et le recadrage est centré, donc commun aux deux volumes. "
        "Le prétraitement du modèle rééchantillonne vers 2 mm et produit un cube de 192³ voxels. Il peut recadrer les bords. "
        "Le contexte et le rendu diffèrent du benchmark 2D. Les scores sont comparables sur les mêmes cas et contrôles, sans isoler l'effet de l'encodeur 3D.", "",
        f"Étendue maximale de la grille d'entrée avant recadrage (entre centres de voxels), en mm : "
        f"{[max(v[i] for v in coverage.values()) for i in range(3)]} selon x, y et z.", "",
        "## Résultats sur les cas 3–10", "",
        "| Critère | NV-Reason-CT |", "| --- | ---: |",
        f"| Référence mieux notée en alignement | {sum(d>0 for d in align)}/{len(align)} |",
        f"| Égalités / inversions en alignement | {align.count(0)} / {sum(d<0 for d in align)} |",
        f"| Plis sévères pénalisés vs CT sans recalage | {sum(d>0 for d in folds)}/{len(folds)} |",
        f"| Translation pénalisée en plausibilité vs CT sans recalage | {sum(d>0 for d in rigid)}/{len(rigid)} |", "",
        "| Cas | Alignement : référence / précoce | Plausibilité : initial / précoce / référence / translation / plis |",
        "| ---: | --- | --- |",
    ]
    for p in range(1,11):
        a = " / ".join(str(score(p,v,"alignment")) if score(p,v,"alignment") is not None else "—"
                       for v in ("reference","bspline_early"))
        b = " / ".join(str(score(p,v,"plausibility")) if score(p,v,"plausibility") is not None else "—" for v in VARIANTS)
        lines.append(f"| {p} | {a} | {b} |")
    lines.extend(["", "## Coût", ""])
    for task in PROMPTS:
        rs = [r for (p,v,t),r in records.items() if p>2 and t==task]
        if rs:
            lines.append(f"- {task} : médiane {statistics.median(r['seconds'] for r in rs):.2f} s par requête, "
                         f"prétraitement compris. Pic PyTorch alloué {max(r['peak_allocated_gib'] for r in rs):.2f} Gio.")
    lines.extend(["", f"Checkpoint BF16, révision {REVISION}, mode réflexion désactivé, plafond de 192 jetons. "
                  "La génération est contrainte au même schéma JSON que dans le benchmark précédent.",
                  f"Manifeste et réponses sur la station : {out}.", ""])
    (out/"RESTITUTION_NV_REASON_CT.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=("prepare", "run", "report"))
    parser.add_argument("--snapshot")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    if args.stage == "run":
        assess(args.out, args.snapshot)
    else:
        {"prepare": prepare, "report": report}[args.stage](args.out)
