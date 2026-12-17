"""Replay DIR-Lab prompts across Ollama Qwen thinking levels."""

import argparse
import base64
import random
import signal
import time
from pathlib import Path
from statistics import median
from urllib.error import URLError

from common import digest, read_json, sha256, write_json
from judges import SCHEMA, api, validate
from volumetric import BASE, MODELS, OPTIONS

OLD = BASE / "runs/volumetric-20261112"
PAIR = OLD / "pairwise-medgemma"
MODEL = MODELS["qwen"]
LEVELS = {"false": False, "medium": "medium", "xhigh": "xhigh"}
OPTIONS = {**OPTIONS, "num_predict": 4096}
CHOICES = (0, 50, 100)
PAIRWISE_SCHEMA = {
    **SCHEMA, "properties": {**SCHEMA["properties"], "score": {"type": "integer", "enum": list(CHOICES)}},
}
VARIANTS = {
    "alignment": ("reference", "bspline_early"),
    "plausibility": ("identity", "fold", "rigid_control"),
}


def inputs():
    manifest = read_json(OLD / "manifest.json")
    pairs = read_json(PAIR / "inputs.json")
    rows = [
        {**r, "prompt": manifest["prompts"][r["task"]],
         "files": {str(OLD / "images" / f): manifest["image_sha256"][f] for f in r["images"]}}
        for r in manifest["records"]
        if r["format"] == "axial16" and r["variant"] in VARIANTS[r["task"]]
    ]
    rows.extend(
        {**r, "id": f"case{r['patient']:02}-{r['reference_side']}", "task": "pairwise", "prompt": pairs["prompt"],
         "files": {str(PAIR / f): fingerprint for f, fingerprint in sorted(r["images"].items())}}
        for r in pairs["records"]
    )
    assert len(rows) == len({r["id"] for r in rows}) == 70
    assert all(len(r["files"]) == 16 for r in rows)
    return rows


def judge(row, level):
    images = [base64.b64encode(Path(f).read_bytes()).decode("ascii") for f in row["files"]]
    response = api("chat", {
        "model": MODEL, "stream": False, "format": PAIRWISE_SCHEMA if row["task"] == "pairwise" else SCHEMA,
        "think": LEVELS[level],
        "keep_alive": "5m", "options": OPTIONS,
        "messages": [{"role": "user", "content": row["prompt"], "images": images}],
    }, timeout=180)
    message = response["message"]
    return {
        "raw": message["content"], "thinking_characters": len(message.get("thinking", "")),
        **{key: response.get(key) for key in ("eval_count", "prompt_eval_count", "done_reason")},
    }


def validate_response(record, task, level):
    if record["done_reason"] != "stop":
        raise ValueError(f"Unexpected end of generation: {record['done_reason']}")
    if bool(record["thinking_characters"]) != (level != "false"):
        raise ValueError("Thinking output does not match the selected level")
    if not 0 < record["prompt_eval_count"] < OPTIONS["num_ctx"] - OPTIONS["num_predict"]:
        raise ValueError("Unexpected context usage")
    result = validate(record["raw"])
    if task == "pairwise" and result["score"] not in CHOICES:
        raise ValueError("Expected a choice of A, B or tie")
    return result


def run(out):
    model = next(m for m in api("tags")["models"] if m["name"] == MODEL)
    history = read_json(OLD / "judgments/qwen/frozen.json")
    assert model["digest"] == history["model"]["digest"]
    show = api("show", {"model": MODEL})
    assert "vision" in show["capabilities"]
    assert all(level in show["thinking"]["values"] for level in LEVELS.values())
    rows = inputs()
    for row in rows:
        assert all(sha256(f) == h for f, h in row["files"].items())
    spec = {
        "model": model["digest"], "engine": api("version"), "options": OPTIONS, "levels": LEVELS,
        "inputs": digest(rows), "code": sha256(__file__),
        "source_manifest": sha256(OLD / "manifest.json"),
        "pairwise_manifest": sha256(PAIR / "inputs.json"),
    }
    frozen = out / "frozen.json"
    if frozen.exists() and read_json(frozen) != spec:
        raise ValueError("Frozen configuration changed")
    write_json(frozen, spec)
    if api("ps")["models"]:
        raise RuntimeError("Ollama already holds a model")

    for level in LEVELS:
        (out / level).mkdir(exist_ok=True)
    rng = random.Random(32)
    loaded = False
    try:
        for pilot, pairwise in ((True, False), (True, True), (False, False), (False, True)):
            stage_rows = [r for r in rows if (r["patient"] <= 2) == pilot
                          and (r["task"] == "pairwise") == pairwise]
            candidates = [(r, level) for r in stage_rows for level in LEVELS]
            rng.shuffle(candidates)
            for i, (row, level) in enumerate(candidates, 1):
                path = out / level / f"{row['id']}.json"
                if path.exists():
                    continue
                record = {"id": row["id"], "level": level, "task": row["task"], "spec": digest(spec)}
                start = time.monotonic()
                try:
                    if not loaded:
                        loaded = True
                        judge(row, level)
                        placement = api("ps")["models"]
                        if len(placement) != 1 or placement[0]["size_vram"] != placement[0]["size"]:
                            raise RuntimeError("Qwen did not fit fully on the GPU")
                        write_json(out / "placement.json", placement)
                    record.update(judge(row, level))
                    record.update(status="ok", **validate_response(record, row["task"], level))
                except (ValueError, TimeoutError, URLError) as exc:
                    record.update(status="error", error=str(exc))
                record["seconds"] = time.monotonic() - start
                write_json(path, record)
                phase = "pilot" if pilot else "evaluation"
                print(f'{phase} {row["task"]} {i}/{len(candidates)} {level} {record["status"]} '
                      f'{record.get("eval_count")} {record["seconds"]:.1f}s', flush=True)
            if pilot:
                for level in LEVELS:
                    for task in {r["task"] for r in stage_rows}:
                        pilot_records = [read_json(out / level / f"{r['id']}.json")
                                         for r in stage_rows if r["task"] == task]
                        if not any(r["status"] == "ok" for r in pilot_records):
                            raise RuntimeError(f"Pilot: no valid response for {level} / {task}")
    finally:
        if loaded:
            api("generate", {"model": MODEL, "keep_alive": 0}, timeout=40)


def report(out):
    rows = inputs()
    spec = read_json(out / "frozen.json")
    assert spec["inputs"] == digest(rows) and spec["code"] == sha256(__file__)
    records, contrasts, pairs = {}, {}, {}
    old_scores = {}
    for row in rows:
        identifier, patient, task = (row[key] for key in ("id", "patient", "task"))
        if task != "pairwise":
            old = read_json(OLD / "judgments/qwen" / f"{identifier}.json")
            assert old["status"] == "ok"
            old_scores[patient, task, row["variant"]] = old["score"]
        for level in LEVELS:
            record = read_json(out / level / f"{identifier}.json")
            assert (record["id"], record["level"], record["task"], record["spec"]) == (
                identifier, level, task, digest(spec))
            if record["status"] == "ok":
                assert validate_response(record, task, level)["score"] == record["score"]
            variant = row["reference_side"] if task == "pairwise" else row["variant"]
            records[patient, level, task, variant] = record
    ref_tre = {
        (r["patient"], r["variant"]): r["tre_mean_mm"] for r in rows if r["task"] == "alignment"
    }
    evaluation = range(3, 11)
    assert all(ref_tre[p, "reference"] < ref_tre[p, "bspline_early"] for p in evaluation)

    def score(p, level, task, variant):
        return records[p, level, task, variant].get("score")

    def gap(p, level, task, first, second):
        a, b = (score(p, level, task, v) for v in (first, second))
        return None if a is None or b is None else a - b

    lines = [
        "# DIR-Lab · Qwen3.8 27B et niveaux de thinking", "",
        f"**{sum(r['status'] == 'ok' for r in records.values())}/210 réponses valides**. "
        "Les cas 1–2 servent au pilote et les cas 3–10 à l'évaluation.", "",
        "Le checkpoint Ollama, les prompts et les rendus des 16 coupes ordonnées sont ceux de la campagne du 12 novembre. "
        "On compare trois niveaux de thinking avec un plafond commun de 4 096 jetons générés, une température de 0, "
        "la graine 32 et un contexte de 16 384 jetons. Le schéma JSON est identique entre les niveaux pour une même tâche.", "",
        "L'alignement porte sur la référence et le B-spline précoce. La plausibilité compare le CT initial "
        "aux plis sévères et à la translation de 8 mm. Pour A/B, les superpositions historiques sont juxtaposées "
        "à chaque coupe et chaque paire est présentée dans les deux sens. Le schéma A/B limite les valeurs à "
        "A, B ou égalité. Au premier pilote à 2 048 jetons, trois des quatre appels A/B en xhigh "
        "ont atteint le plafond avant de produire leur verdict.", "",
        "## Notes indépendantes sur les cas 3–10", "",
        "| Thinking | Corrects | Égalités | Inversions | Paires absentes | Plis pénalisés | Translations pénalisées |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    old_alignment = [old_scores[p,"alignment","reference"] - old_scores[p,"alignment","bspline_early"]
                     for p in evaluation]
    old_fold = [old_scores[p,"plausibility","identity"] - old_scores[p,"plausibility","fold"] for p in evaluation]
    old_rigid = [old_scores[p,"plausibility","identity"] - old_scores[p,"plausibility","rigid_control"]
                 for p in evaluation]
    for level in LEVELS:
        d = [gap(p, level, "alignment", "reference", "bspline_early") for p in evaluation]
        folds = [gap(p, level, "plausibility", "identity", "fold") for p in evaluation]
        rigid = [gap(p, level, "plausibility", "identity", "rigid_control") for p in evaluation]
        contrasts[level] = d, folds, rigid
    for level, triplet in [("false historique, 192 jetons", (old_alignment, old_fold, old_rigid)), *contrasts.items()]:
        d, f, r = ([x for x in values if x is not None] for values in triplet)
        lines.append(f"| {level} | {sum(x > 0 for x in d)} | {d.count(0)} | {sum(x < 0 for x in d)} | "
                     f"{8-len(d)} | {sum(x > 0 for x in f)}/{len(f)} | {sum(x > 0 for x in r)}/{len(r)} |")
    original_matches = sum(score(p, "false", t, v) == old for (p, t, v), old in old_scores.items())
    lines += ["", f"Le bras sans thinking à 4 096 jetons reproduit **{original_matches}/50** notes historiques à 192 jetons. "
              "Les plis et les translations sont comptés comme pénalisés si leur note est strictement inférieure à celle du CT initial.", "",
              "## Choix A/B sur les cas 3–10", "",
              "| Thinking | Référence choisie des deux côtés | Précoce choisi des deux côtés | Même côté deux fois | Au moins une égalité¹ | Paires absentes |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for level in LEVELS:
        choices = [(score(p, level, "pairwise", "left"), score(p, level, "pairwise", "right")) for p in evaluation]
        pairs[level] = choices
        complete = [c for c in choices if None not in c]
        lines.append(f"| {level} | {complete.count((0,100))}/8 | {complete.count((100,0))} | "
                     f"{complete.count((0,0))+complete.count((100,100))} | "
                     f"{sum(50 in c for c in complete)} | {8-len(complete)} |")
    lines += ["", "¹ Parmi les paires complètes.", "",
              "## Détail par cas", "",
              "Pour chaque niveau, les valeurs sont l'écart de note référence moins précoce, "
              "puis les choix quand la référence est placée à gauche et à droite.", "",
              "| Cas | TRE référence / précoce (mm) | false | medium | xhigh |",
              "| ---: | --- | --- | --- | --- |"]
    symbols = {0: "gauche", 50: "égalité", 100: "droite", None: "—"}
    for i, p in enumerate(evaluation):
        row = [str(p), " / ".join(f"{ref_tre[p, v]:.2f}" for v in VARIANTS["alignment"])]
        for level in LEVELS:
            delta = contrasts[level][0][i]
            a, b = (symbols[x] for x in pairs[level][i])
            row.append(f"{delta:+d}, {a} / {b}" if delta is not None else f"—, {a} / {b}")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Coût et validité sur les cas 3–10", "",
              "| Thinking | Type | Valides | Latence médiane | Jetons générés, médiane | Réponses au plafond |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for level in LEVELS:
        for task in (*VARIANTS, "pairwise"):
            rs = [r for (patient, mode, condition, _), r in records.items() if patient > 2 and mode == level and condition == task]
            tokens = [r["eval_count"] for r in rs if r.get("eval_count") is not None]
            lines.append(f"| {level} | {task} | {sum(r['status'] == 'ok' for r in rs)}/{len(rs)} | "
                         f"{median(r['seconds'] for r in rs):.2f} s | {median(tokens) if tokens else '—'} | "
                         f"{sum(r.get('done_reason') == 'length' for r in rs)} |")
    lines.extend(["", "Données et journaux sur la station dans "
                  f"`{out}`. L'analyse porte sur huit cas déjà étudiés.", ""])
    (out / "RESTITUTION_QWEN_THINKING.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=("run", "report"))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    (run if args.stage == "run" else report)(args.folder)
