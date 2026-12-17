"""Reprend les scores et produit des prédictions hors patient, condition par condition."""

import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from common import digest, read_json, sha256, write_json
from scripts.mechanistic.evaluation import (
    NEGATIVE,
    POSITIVE,
    global_probes,
    grouped,
    mean_present,
    spatial_probes,
    summarize,
)
from scripts.mechanistic.storage import atomic_npz, bind, read_shard


def csv_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)


def write_predictions(path, rows):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    with tmp.open("rb+") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def read_predictions(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def field(row, target):
    if target in {"fold_mm3", "j_negative_integral"}:
        return row.get("metrics", {}).get(target)
    if target == "family_label":
        return int(row["family"] == "factorial")
    return row.get(target)


def actual(row, target):
    y = field(row, target)
    if target == "label":
        return int(y == "positive") if y in (POSITIVE, *NEGATIVE) else None
    if target in {"fold_mm3", "j_negative_integral"} and row["label"] != POSITIVE:
        return None
    return y


def augment(p, row, task, stage, mode, method, target, family=None, probability=False, calibrated=False):
    metadata = {k: row.get(k) for k in (
        "parent", "regime", "format", "orientation", "family", "variant", "site", "label_3d", "label",
        "nominal_amplitude_mm", "nominal_diameter_mm", "target_mm3", "n_visible", "resolution_px", "base_key",
    )}
    return dict(**p, **metadata, task=task, stage=stage, mode=mode, method=method, target=target,
            family_holdout=family, probability=probability, calibrated=calibrated,
            metrics=row.get("metrics"), fold_traversed=any(f["has_fold"] for f in row["frames"]))


def source_index(examples, root):
    status = read_json(root / "config.json")
    signature = digest(status)
    results = {}
    for row in examples:
        key = row["key"]
        path = root / "rows" / key[:2]
        record = read_shard(path, key, signature)
        if record:
            results[key] = (path/f"{key}.npz", record)
    return results


def stage_examples(group, sources, stage):
    rows = []
    for item in group:
        info = sources.get(item["key"])
        if info is None:
            continue
        path, record = info
        if stage == "input_native":
            with np.load(path, allow_pickle=False) as arrays:
                values = dict(candidate=arrays["pixel_candidate"], reference=arrays["pixel_reference"])
            if item["regime"] == "vlm_native" and item["task"] == "alignment":
                # The native intensity baseline can use both HU planes.
                # Its pair branch is labelled separately from the VLM input.
                values["candidate"] = np.concatenate(tuple(values.values()))
            detail = {}
        else:
            detail = next((r for r in record["stages"] if r["stage"] == stage), None)
            if detail is None:
                continue
            prefix = detail["prefix"] + "_"
            names = ("candidate", "reference", "grid", "grid_delta", "active", "localized", "distance_map")
            with np.load(path, allow_pickle=False) as arrays:
                values = {n: arrays[prefix + n] for n in names if prefix + n in arrays.files}
            values.setdefault("reference", None)
        row = dict(key=item["key"], case=item["case"], format=item["format"], family=item["family"],
                   regime=item["regime"], label=item["label"], parent=item["parent"],
                   resolution_px=item.get("resolution_px"),
                   family_label=field(item, "family_label"),
                   tre_visible_mm=item.get("tre_visible_mm"), tre_global_mm=item.get("tre_global_mm"),
                   fold_mm3=field(item, "fold_mm3"), j_negative_integral=field(item, "j_negative_integral"),
                   **values)
        if len(item["frames"]) == 1 and len(item["frames"][0]["geometry"]) == 1:
            geom = item["frames"][0]["geometry"][0]
            row["pitch_mm"] = [512 * x / 16 for x in geom["pitch_mm"]]
        rows.append((row, detail))
    return rows


def raw_scores(row, detail, config):
    outputs = {}
    for source, getter in (("native", "native_scores"), ("panel", "panel_scores")):
        for metric in ("mae", "rms", "lncc", "ssim", "gradient"):
            total = mean_present([f[getter].get(metric) for f in row["frames"]])
            if total is not None:
                outputs[f"{source}_{metric}"] = 1-total if metric in {"lncc", "ssim"} else total
    if detail.get("legacy_cosine") is not None:
        outputs["legacy_cosine"] = 1-detail["legacy_cosine"]
    for key in ("global_scores", "scores", "focus_scores", "compact_scores", "compact_focus_scores", "rendered"):
        for metric, value in detail.get(key, {}).items():
            if value is not None:
                outputs[f"{key}_{metric}"] = 1-value if metric in {"lncc", "ssim"} else value
    return outputs


def scalar_predictions(rows, by_key, config, task, stage, targets):
    """Les distances et notes sont orientées par le protocole, jamais après le test."""
    for item, detail in rows:
        case, key = item["case"], item["key"]
        if case not in config["test_cases"]:
            continue
        base = by_key[key]
        scores = raw_scores(base, detail, config)
        if stage != "input_native":
            scores = {k: v for k, v in scores.items() if not k.startswith(("native_", "panel_"))}
        for target in targets:
            y = actual(base, target)
            if y is None:
                continue
            for name, value in scores.items():
                yield augment(dict(key=key, case=case, actual=y, score=value), base, task, stage,
                              "roi_oracle" if "focus_" in name else "paired", name, target)


def choose_probes(stage, task, regime, rows):
    modes = ["single"] if task == "folds" or regime == "vlm_native" else []
    if any(r["reference"] is not None for r, _ in rows) and not (task=="alignment" and regime=="vlm_native"):
        modes.append("paired")
    probes = []
    priority = stage.split("@")[0] in ("llm_visual_input", "encoder_final", "input_native", "input_processed")
    for mode in modes:
        probes.extend((mode, s) for s in ("raw_linear_controlled", "nonlinear"))
        if mode == "paired":
            probes.append((mode, "difference_linear"))
        if priority:
            probes.append((mode, "raw_linear"))
    if stage == "input_native":
        probes.append(("single", "constant"))
    return probes


def experiment(group, stage, sources, examples, out, config, protocol_hash):
    task, regime = group[0]["task"], group[0]["regime"]
    branch = out / (digest([stage, task, regime])[:20])
    done = branch / "done.json"
    if done.exists():
        old = read_json(done)
        if old["protocol"] != protocol_hash:
            raise ValueError(f"Les prédictions {branch.name} relèvent d’un autre jeu de scores")
        return branch
    rows = stage_examples(group, sources, stage)
    if not rows:
        return None
    branch.mkdir(parents=True, exist_ok=True)
    targets = ["tre_visible_mm", "tre_global_mm"] if task == "alignment" else ["label"]
    if task == "folds" and stage in ("input_native", "input_processed", "encoder_final", "llm_visual_input"):
        targets += ["fold_mm3", "j_negative_integral"]
    by_key, predictions, logs = examples, list(scalar_predictions(rows, examples, config, task, stage, targets)), []
    training = [r for r, _ in rows]

    def save(case, weights, ident):
        atomic_npz(branch / "weights" / ident / f"case{case:02}.npz", weights)

    for target in targets:
        for mode, method in choose_probes(stage, task, regime, rows):
            ident = f"{target}-{mode}-{method}"
            fitted, folds = global_probes(training, target, mode, method, config,
                                         save=lambda case, weights: save(case, weights, ident))
            prediction_type = target == "label"
            predictions.extend(augment(x, by_key[x["key"]], task, stage, mode, method, target,
                                        probability=prediction_type, calibrated=not prediction_type) for x in fitted)
            logs.append(dict(model=ident, folds=folds))
    if task == "folds" and stage in ("input_native", "llm_visual_input"):
        method = "label_permutation"
        fitted, folds = global_probes(training, "label", "single", "raw_linear_controlled", config, shuffled=True)
        predictions.extend(augment(x, by_key[x["key"]], task, stage, "single", method, "label",
                                    probability=True) for x in fitted)
        logs.append(dict(model=method, folds=folds))
        if regime == "controlled" and len({r["family"] for r in training}) > 1:
            family_rows = [r for r in training if r["format"] in ("plein_champ", "focus3_full")]
            name = "classification_famille"
            fitted, folds = global_probes(family_rows, "family_label", "single", "raw_linear_controlled",
                                         config, save=lambda case, w: save(case, w, name))
            predictions.extend(augment(x, by_key[x["key"]], task, stage, "single", name, "family_label",
                                       probability=True) for x in fitted)
            logs.append(dict(model=name, folds=folds))
            for holdout in ("ptvreg_compression", "factorial"):
                name = "sans_famille_" + holdout
                fitted, folds = global_probes(training, "label", "single", "raw_linear_controlled", config,
                                             family=holdout, save=lambda case, w: save(case, w, name))
                predictions.extend(augment(x, by_key[x["key"]], task, stage, "single", "raw_linear_controlled",
                                            "label", holdout, probability=True) for x in fitted)
                logs.append(dict(model=name, folds=folds))
    if task == "folds" and stage != "input_native":
        for mode in ("single", "paired"):
            fitted, folds = spatial_probes(training, mode, config,
                                          save=lambda case, w: save(case, w, f"spatial-{mode}"))
            maps = {p["key"]: p.pop("maps") for p in fitted}
            if maps:
                atomic_npz(branch / f"spatial-{mode}.npz", maps, compress=True)
            for p in fitted:
                predictions.append(augment(p, by_key[p["key"]], task, stage, mode, "spatial_top", "label"))
                for pooling in ("mean", "max"):
                    pooled = {**p, "score": p[f"pooled_{pooling}"]}
                    predictions.append(augment(pooled, by_key[p["key"]], task, stage, mode,
                                               f"spatial_{pooling}", "label"))
            logs.append(dict(model=f"spatial-{mode}", folds=folds))
    write_predictions(branch / "predictions.jsonl.gz", predictions)
    write_json(branch / "folds.json", logs)
    write_json(done, dict(protocol=protocol_hash, stage=stage, task=task, regime=regime, examples=len(rows),
                          predictions=len(predictions), trained_conditions=sum(bool(r["folds"]) for r in logs)))
    return branch


def ordered_labels(rows):
    return {k: len(v) for k, v in grouped(rows, lambda r: r["label"] or "alignment").items()}


def summarize_conditions(predictions, config):
    sections = grouped(predictions, lambda r: tuple(r[k] for k in (
        "task", "target", "regime", "stage", "mode", "method", "family_holdout")))
    result, cells = [], []
    for fields, rows in sections.items():
        task, target, regime, stage, mode, method, family = fields
        kind = "binary" if target in {"label", "family_label"} else "regression"
        header = dict(zip(("task", "target", "regime", "stage", "mode", "method", "family_holdout"), fields))
        scopes = [("all", rows)]
        if target == "label":
            scopes += [("hard_negative", [r for r in rows if r["label"] != "witness"])]
            if regime == "controlled":
                scopes += [("hard_negative_primary", [r for r in rows if r["label"] != "witness"
                                                     and r["format"] in {"plein_champ","focus3_full"}])]
        for format_, points in grouped(rows, lambda r: r["format"]).items():
            scopes.append((format_, points))
        for name, scope in scopes:
            if not scope:
                continue
            stats = summarize(scope, kind, config)
            local = {}
            for k in ("dice", "iou", "token_auprc", "pointing", "peak_error_mm", "false_areas"):
                if method == "spatial_top":
                    local[k] = mean_present([r.get(k) for r in scope])
            result.append(dict(**header, scope=name, **stats, localization=local))
        if target == "label" and family is None:
            candidates = [r for r in rows if r["family"]=="factorial" and r["label"]!="witness"]
            for (fmt, diameter, amplitude), points in grouped(candidates, lambda r: (
                    r["format"], r["nominal_diameter_mm"], r["nominal_amplitude_mm"])).items():
                both = [part for part in grouped(points, lambda r: tuple(r["parent"])).values()
                        if {r["actual"] for r in part} == {0, 1}]
                kept = [v for part in both for v in part]
                n = len({v["case"] for v in kept})
                record = dict(**header, format=fmt, diameter_mm=diameter, amplitude_mm=amplitude,
                              patients=n, paired_groups=len(both), series=len(kept),
                              status="adequate" if n >= config["minimum_cell_patients"] else "insufficient_support")
                if record["status"] == "adequate":
                    metrics = summarize(kept, "binary", config)["macro"]
                    record.update(auroc=metrics.get("auroc"), auprc=metrics.get("auprc"),
                                  sensitivity=metrics.get("sensitivity"), fpr=metrics.get("fpr"))
                cells.append(record)
    return result, cells


def evaluate_model(examples, score_root, output, config, dataset_stamp, stages=None):
    scored = read_json(score_root / "scoring.json")
    if scored["missing"]:
        output = output / "partial" / digest(scored["missing"])[:20]
    output.mkdir(parents=True, exist_ok=True)
    here = Path(__file__)
    protocol = dict(dataset=dataset_stamp, config=config, stages=stages,
                    code={p.name:sha256(p) for p in (here, here.with_name("evaluation.py"))},
                    scoring=read_json(score_root / "config.json"), missing=scored["missing"])
    bind(output / "evaluation.json", protocol)
    sources = source_index(examples, score_root)
    by_key = {r["key"]: r for r in examples}
    available = dict.fromkeys(["input_native", *(d["stage"] for _, decoded in sources.values() for d in decoded["stages"])])
    branches = []
    for stage in available:
        if stages and stage not in stages and stage != "input_native":
            continue
        for group in grouped(examples, lambda r: (r["task"], r["regime"])).values():
            branch = experiment(group, stage, sources, by_key, output / "experiments", config, digest(protocol))
            if branch:
                branches.append(branch)
        print(f"Évaluation {score_root.name} · {stage}", flush=True)
    summary, cells = [], []
    for branch in branches:
        records, matched = summarize_conditions(list(read_predictions(branch / "predictions.jsonl.gz")), config)
        summary.extend(records)
        cells.extend(matched)
    metric_rows = []
    for g in summary:
        metadata = {k: v for k, v in g.items() if k not in ("macro", "per_patient", "micro", "localization")}
        metric_rows.extend(dict(**metadata, statistic=k, **{f"macro_{key}": val for key, val in d.items()},
                                micro=g["micro"].get(k)) for k, d in g["macro"].items())
    csv_table(output / "métriques.csv", metric_rows)
    csv_table(output / "cellules-taille-amplitude.csv", cells)
    counts = dict(planned=len(examples), scored=len(sources), label_counts=ordered_labels(examples),
                  branches=[p.name for p in branches], stages=list(available), output=str(output))
    write_json(output / "bilan.json", dict(**counts, statistics=summary, detectability=cells))
    return counts
