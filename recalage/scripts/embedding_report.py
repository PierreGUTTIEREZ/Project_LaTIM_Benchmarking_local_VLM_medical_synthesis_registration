"""Restitution CPU des représentations visuelles sur la station où résident les cartes."""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import digest, read_json, sha256, write_json  # noqa: E402
from embedding_benchmark import committed_row  # noqa: E402
from final_reports import (  # noqa: E402
    TRE_TIE_MM,
    bootstrap,
)
from scripts.embedding_encoder import VISUAL_SHAPES, judge_assets  # noqa: E402

METHODS = ("vlm_score", "cosine_similarity", "ncc")
LABELS = {
    "cosine_similarity": "Similarité cosinus",
    "ncc": "Corrélation locale des HU",
}
MODEL_NAMES = dict(qwen="Qwen", gemma="Gemma", minicpm="MiniCPM", nemotron="Nemotron",
                   tencent="Tencent WeMM-Ecom", muse="Muse Glimmer")
FORMAT_ABSENT = "format absent du manifeste VLM jugé"


def groups(items, keys):
    result = defaultdict(list)
    for row in items:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def unique(rows, key):
    indexed = {}
    for row in rows:
        value = row[key]
        if value in indexed:
            raise ValueError(f"Doublon de {key} {value}")
        indexed[value] = row
    return indexed


def journal_snapshot(path):
    """Un instantané inclut les enregistrements terminés, y compris les échecs."""
    if not path.is_file():
        return b"", dict(bytes=0, sha256=hashlib.sha256(b"").hexdigest(), complete_lines=0,
                         trailing_bytes=0)
    with path.open("rb") as stream:
        end = os.fstat(stream.fileno()).st_size
        data = stream.read(end)
    raw = data[: data.rfind(b"\n") + 1]
    stamp = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                 complete_lines=raw.count(b"\n"), trailing_bytes=len(data) - len(raw))
    return raw, stamp


def load_judgments(manifest_path, folder, modes, encoder):
    document = manifest_path.read_bytes()
    fingerprint = hashlib.sha256(document).hexdigest()
    run = read_json(folder / "run.json")
    if run["manifest_sha256"] != fingerprint:
        raise ValueError("Le journal VLM et le manifeste désignent deux campagnes différentes")
    manifest = json.loads(document)
    rows = unique(manifest["rows"], "id")
    model = encoder.get("model", "qwen")
    inventory = run["inventory"][model]
    available_modes = inventory["modes"]
    expected = inventory["model_digest"] if model == "qwen" else judge_assets(inventory)
    if encoder.get("judge_digest" if model == "qwen" else "judge_assets") != expected:
        raise ValueError("La version du VLM jugé diffère du projecteur de l'expérience")
    modes = list(dict.fromkeys(modes or available_modes))
    if not set(modes) <= set(available_modes):
        raise ValueError(f"Modes inconnus pour cette campagne : {modes}")
    raw, stamp = journal_snapshot(folder / f"{model}.jsonl")
    judgments = {}
    for line in raw.splitlines():
        rec = json.loads(line)
        key = (rec["requested_mode"], rec["input"])
        if (rec["model"] != model or key[0] not in available_modes or key[1] not in rows
                or rows[key[1]]["partition"] != run["partition"] or key in judgments):
            raise ValueError(f"Entrée VLM ambiguë ou inconnue {key}")
        if rec["status"] == "ok" and rec.get("effective_mode") != key[0]:
            raise ValueError(f"Mode VLM effectif incompatible {key}")
        judgments[key] = dict(status=rec["status"], answer=rec.get("answer"),
                              wall_seconds=rec.get("wall_seconds"))
    stamp.update(manifest_sha256=fingerprint, freeze_sha256=run["freeze_sha256"],
                 partition=run["partition"], blocks=run.get("blocks"), model=model, inventory=inventory)
    return rows, judgments, modes, stamp


def validate_identity(series, row, variant, layout):
    task = "alignment" if series["experiment"] == "alignment" else "plausibility"
    fields = ("case", "partition", "orientation", "indices")
    if (any(row[k] != series[k] for k in fields) or row["variant"] != variant
            or row["task"] != task or row["layout"] != layout
            or row["mosaic"] != (series["format"] == "mosaic3")
            or bool(row["center"]) != (series["format"] == "focus3_128mm")
            or row["window"] != "gris_historique"):
        raise ValueError(f"Présentation VLM incompatible avec {series['series_id']} / {row['id']}")
    if row["site"] is not None and row["site"] != series["site"]:
        raise ValueError("Foyer du zoom VLM différent du foyer encodé")
    measurement = row["reference"][0]
    if variant != "control" and measurement.get("site") is not None:
        if measurement["site"] != series["site"]:
            raise ValueError("Foyer de la variante différent du foyer encodé")
    metric = "tre" if task == "alignment" else "fraction"
    if variant == series["variant"] and not np.isclose(series[metric], measurement[metric], atol=1e-10, rtol=1e-8):
        raise ValueError(f"Référence {metric} différente pour {row['id']}")


def judgment(series, manifest, records, mode, blocks, row_id, variant, layout):
    if row_id is None or row_id not in manifest:
        return None, FORMAT_ABSENT, None
    row = manifest[row_id]
    validate_identity(series, row, variant, layout)
    if blocks and not set(blocks).intersection(row["blocks"]):
        return None, "hors blocs VLM exécutés", None
    record = records.get((mode, row_id))
    if record is None:
        return None, "aucune réponse dans le journal", None
    status = record["status"]
    if status != "ok":
        return None, status, record.get("wall_seconds")
    value = record["answer"]["score"]
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError(f"Note invalide marquée valide pour {row_id}")
    return value, status, record.get("wall_seconds")


def joined_scores(series, manifest, records, modes, blocks):
    joined = []
    for item in series:
        is_fold = item["experiment"] == "folds"
        presentations = [(item["vlm_layout"], item["row_id"])]
        if item.get("separate_row_id"):
            presentations.append(("separate", item["separate_row_id"]))
        for mode in modes:
            for layout, row_id in presentations:
                score, status, seconds = judgment(item, manifest, records, mode, blocks, row_id,
                                                  item["variant"], layout)
                control = control_status = penalty = None
                if is_fold:
                    control, control_status, _ = judgment(
                        item, manifest, records, mode, blocks, item["control_row_id"], "control", layout)
                    if control is not None and score is not None:
                        penalty = control - score
                joined.append(dict(**{k: item.get(k) for k in (
                    "series_id", "case", "partition", "experiment", "orientation", "format", "variant",
                    "site", "indices", "tre", "fraction", "target_mm3", "status", "cosine_similarity",
                    "cosine_distance", "ncc", "mae_hu", "total_slices", "usable_slices", "roi_slices",
                    "fold_hit_slices", "eligible_patches", "valid_patches", "invalid_embedding_patches",
                    "ncc_patches", "control_row_id",
                    "map_file", "largest_mm3", "strength", "source_manifest_sha256",
                )}, mode=mode, presentation=layout, vlm_row_id=row_id, vlm_score=score,
                    vlm_status=status, vlm_wall_seconds=seconds, control_score=control,
                    control_status=control_status, penalty=penalty))
    return joined


def compare_pair(a, b, key, eps):
    if a[key] is None or b[key] is None:
        return "missing"
    delta = a[key] - b[key]  # a has the smaller TRE.
    if abs(delta) <= eps or np.isclose(abs(delta), eps, rtol=1e-10, atol=1e-14):
        return "tie"
    return "correct" if delta > 0 else "inverted"


def alignment(panels, eps):
    summaries, details = [], []
    for (fmt, plane, mode, layout), panel in panels.items():
        header = dict(format=fmt, orientation=plane, mode=mode, presentation=layout)
        for (case,), group in groups(panel, ["case"]).items():
            unique(group, "variant")
            if len({tuple(r["indices"]) for r in group}) != 1:
                raise ValueError("Positions différentes dans un classement apparié")
            for a, b in combinations(sorted(group, key=lambda r: (r["tre"], r["variant"])), 2):
                gap = b["tre"] - a["tre"]
                near = gap <= TRE_TIE_MM or np.isclose(gap, TRE_TIE_MM, rtol=0, atol=1e-12)
                details.append(dict(**header, case=case, better=a["series_id"], worse=b["series_id"],
                                    gap_mm=gap, quasi_equal_tre=bool(near),
                                    **{k: compare_pair(a, b, k, eps[k]) for k in METHODS}))
        pairs = [p for p in details if all(p[k] == v for k, v in header.items())]
        common = [p for p in pairs if all(p[k] != "missing" for k in METHODS)]
        for scope in ("all", "matched"):
            points = panel if scope == "all" else [r for r in panel if all(r[k] is not None for k in METHODS)]
            for key in METHODS:
                counts = Counter()
                by_case = defaultdict(list)
                for p in pairs if scope == "all" else common:
                    verdict = "quasi_equal_tre" if p["quasi_equal_tre"] else p[key]
                    counts[verdict] += 1
                    if verdict not in ("quasi_equal_tre", "missing"):
                        by_case[p["case"]].append(verdict == "correct")
                valid = [r for r in points if r[key] is not None]
                rho = None
                if len({r["tre"] for r in valid}) > 1 and len({r[key] for r in valid}) > 1:
                    rho = float(spearmanr([-r["tre"] for r in valid], [r[key] for r in valid]).statistic)
                patient_rho = {}
                for (case,), group in groups(valid, ["case"]).items():
                    if len({r["tre"] for r in group}) > 1 and len({r[key] for r in group}) > 1:
                        patient_rho[case] = [float(spearmanr([-r["tre"] for r in group],
                                                           [r[key] for r in group]).statistic)]
                summaries.append(dict(**header, scope=scope, method=key,
                                      **{v: counts[v] for v in ("correct", "tie", "inverted", "missing", "quasi_equal_tre")},
                                      planned_pairs=len(pairs), all_method_pairs=len(common),
                                      points=len(valid), spearman_minus_tre=rho,
                                      patient_spearman=bootstrap(patient_rho),
                                      patient_rate=bootstrap(by_case)))
    return summaries, details


def fold_levels(panels):
    result = []
    for (fmt, plane, mode, layout), panel in panels.items():
        header = dict(format=fmt, orientation=plane, mode=mode, presentation=layout)
        levels = groups(panel, ["target_mm3"])
        strongest_sites = {(row["case"], row["site"]) for row in levels.get((6000,), [])}
        for (variant_level,), available in levels.items():
            scopes = [("all", available)]
            if strongest_sites:
                scopes.append(("present_to_6000mm3", [r for r in available
                                                     if (r["case"], r["site"]) in strongest_sites]))
            for scope, rows in scopes:
                if rows:
                    result.append(fold_level(rows, dict(**header, target_mm3=variant_level, scope=scope)))
    return result


def fold_level(rows, header):
    estimates = {}
    for key in ("cosine_distance", "penalty", "mae_hu"):
        by_case = defaultdict(list)
        for row in rows:
            if row[key] is not None:
                by_case[row["case"]].append(row[key])
        estimates[key] = bootstrap(by_case)
    return dict(**header, sites=len({(r["case"], r["site"]) for r in rows}),
                cases=len({r["case"] for r in rows}), series=len(rows),
                roi_present=sum(r["roi_slices"] > 0 for r in rows),
                fold_intersected=sum(r["fold_hit_slices"] > 0 for r in rows),
                valid_cosine=sum(r["cosine_distance"] is not None for r in rows),
                valid_penalty=sum(r["penalty"] is not None for r in rows),
                paired_scores=sum(r["penalty"] is not None and r["cosine_distance"] is not None for r in rows),
                median_j_negative_pct=median(100 * r["fraction"] for r in rows), **estimates)


def zoom_changes(joined):
    focused = [r for r in joined if r["format"] in ("focus3_full", "focus3_128mm")]
    result = []
    for (case, site, variant, plane, mode), points in groups(
        focused, ["case", "site", "variant", "orientation", "mode"]
    ).items():
        views = unique(points, "format")
        full, zoom = views.get("focus3_full"), views.get("focus3_128mm")
        if full and zoom and full["indices"] != zoom["indices"]:
            raise ValueError("Les positions plein champ et recadrées diffèrent")
        change = {}
        for key in ("cosine_distance", "penalty", "mae_hu"):
            change[key] = (zoom[key] - full[key] if full and zoom and zoom[key] is not None
                           and full[key] is not None else None)
        result.append(dict(case=case, site=site, variant=variant, orientation=plane, mode=mode,
                           full_series=full["series_id"] if full else None,
                           zoom_series=zoom["series_id"] if zoom else None, **change))
    return result


def plot_alignment(pdf, panels, model_name):
    for (fmt, plane, mode, layout), panel in panels.items():
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True, sharex=True)
        for axis, key in zip(axes, METHODS, strict=True):
            common = 0
            for row in panel:
                if row[key] is None:
                    continue
                matched = all(row[k] is not None for k in METHODS)
                common += matched
                axis.scatter(row["tre"], row[key], s=18, c="#176687" if matched else "#949494", alpha=.8)
            axis.set(xlabel="TRE (mm)", ylabel=LABELS.get(key, f"Note {model_name} (/100)"))
            axis.grid(alpha=.22)
        fig.suptitle(f"pTVreg · {plane} · {fmt} · {model_name} {mode}, {layout}\n"
                     f"Bleu : candidats communs ({common}/{len(panel)}) · Gris : mesure disponible seule")
        pdf.savefig(fig)
        plt.close(fig)


def plot_folds(pdf, panels, model_name):
    for (fmt, plane, mode, _), panel in panels.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True, sharex=True)
        for axis, key, label in zip(axes, ("penalty", "cosine_distance"),
                                    ("Note témoin − note variante (points)", "Distance cosinus au témoin"), strict=True):
            for (case, _site), points in groups(panel, ["case", "site"]).items():
                points = sorted(points, key=lambda r: -1 if r["target_mm3"] is None else r["target_mm3"])
                x = [100 * r["fraction"] for r in points]
                y = [np.nan if r[key] is None else r[key] for r in points]
                color = plt.get_cmap("tab10")((case - 1) % 10)
                axis.plot(x, y, color=color, alpha=.42, lw=.9)
                for xi, yi, row in zip(x, y, points, strict=True):
                    if not np.isfinite(yi):
                        continue
                    marker = ("s" if row["variant"] == "control" else "D" if row["target_mm3"] == 0
                              else "o" if row["fold_hit_slices"] else "x")
                    axis.plot(xi, yi, marker=marker, markersize=4, color=color)
            axis.set(xlabel="Masque pulmonaire avec J < 0 (%)", ylabel=label)
            axis.grid(alpha=.22)
        legend = [Line2D([], [], marker=marker, color="0.35", ls="", label=label)
                  for marker, label in (("s", "Témoin"), ("D", "Compression sans pli"),
                                        ("o", "Pli traversé"), ("x", "Pli hors coupes"))]
        axes[1].legend(handles=legend, fontsize=8)
        matched = sum(r["penalty"] is not None and r["cosine_distance"] is not None for r in panel)
        fig.suptitle(f"Compressions · {plane} · {fmt} · {model_name} {mode} · une ligne par foyer\n"
                     f"{matched}/{len(panel)} séries ont une distance et une pénalité disponibles")
        pdf.savefig(fig)
        plt.close(fig)


def local_page(pdf, folder, rows, title):
    examples = []
    for row in rows:
        with np.load(folder / row["map_file"], allow_pickle=False) as archive:
            examples.append({k: archive[k] for k in archive.files})
    scale = max((np.nanmax(e["distance"]) for e in examples), default=.01)
    fig, axes = plt.subplots(len(rows), 4, squeeze=False, figsize=(11, 3 * len(rows)),
                             constrained_layout=True)
    cmap = plt.get_cmap("magma").with_extremes(bad="#c8c8c8")
    for row, example, ax in zip(rows, examples, axes, strict=True):
        ct = example["candidate"]
        ax[0].imshow(example["reference"], cmap="gray", vmin=0, vmax=255)
        ax[1].imshow(ct, cmap="gray", vmin=0, vmax=255)
        distances = example["distance"]
        extent = (-.5, ct.shape[1] - .5, ct.shape[0] - .5, -.5)
        image = ax[2].imshow(distances, cmap=cmap, vmin=0, vmax=max(scale, .001),
                             interpolation="nearest", extent=extent)
        invalid = example["eligible"] & ~np.isfinite(distances)
        if invalid.any():
            ax[2].imshow(np.ma.masked_where(~invalid, invalid), cmap=ListedColormap(["#318ce7"]), vmin=0, vmax=1,
                         interpolation="nearest", extent=extent)
        ax[3].imshow(ct, cmap="gray", vmin=0, vmax=255)
        if example["roi"].any() and not example["roi"].all():
            ax[3].contour(example["roi"], [.5], colors="#48d2f3", linewidths=.7)
        jac = example["jac_negative"]
        if jac.any():
            ax[3].imshow(np.ma.masked_where(~jac, jac), cmap="autumn_r", vmin=0, vmax=1, alpha=.7)
        measure = (f"TRE {row['tre']:.3f} mm" if row["tre"] is not None
                   else f"J < 0 : {100 * row['fraction']:.4f} %")
        for axis, label in zip(ax, ("Fixe ou témoin", f"{row['variant']} · {measure}",
                                    "1 − cosinus par patch", "Région cyan · J < 0 rouge"), strict=True):
            axis.set_title(label, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
        ax[0].set_ylabel(f"Cas {row['case']} · {row['orientation']}\nCoupe {int(example['index'])}", fontsize=9)
        fig.colorbar(image, ax=ax[2], shrink=.7)
    fig.suptitle(title + "\nGris : patch hors analyse · Bleu : vecteur inexploitable", fontsize=12)
    pdf.savefig(fig)
    plt.close(fig)


def plot_examples(pdf, folder, joined, pairs, model_name):
    by_id = {r["series_id"]: r for r in joined if r["map_file"]}
    available = [p for p in pairs if not p["quasi_equal_tre"] and p["better"] in by_id and p["worse"] in by_id
                 and p["vlm_score"] in {"correct", "inverted"}
                 and p["cosine_similarity"] in {"correct", "inverted"}]
    available.sort(key=lambda p: (p["format"] != "mosaic3", p["mode"] != "medium", -p["gap_mm"]))
    for agreement in (True, False):
        pair = next((p for p in available if (p["vlm_score"] == p["cosine_similarity"]) == agreement), None)
        if pair:
            label = "accord" if agreement else "désaccord"
            local_page(pdf, folder, [by_id[pair[k]] for k in ("better", "worse")],
                       f"Alignement · {label} {model_name} {pair['mode']} / cosinus · {pair['format']}")
    folds = [r for r in by_id.values() if r["fold_hit_slices"] and r["format"] in ("focus3_full", "focus3_128mm")]
    for group in groups(folds, ["case", "site", "variant", "orientation"]).values():
        if len(group) == 2:
            local_page(pdf, folder, sorted(group, key=lambda r: r["format"], reverse=True),
                       "Pli traversé · exemples en plein champ et recadrés sur 128 mm")
            break


def write_table(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=columns)
        table.writeheader()
        for row in rows:
            table.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                            for k, v in row.items()})


def compute_cost(folder, run_hash, series, joined):
    attempts = [read_json(p) for p in sorted((folder / "attempts").glob("*.json"))]
    if any(p["run_sha256"] != run_hash for p in attempts):
        raise ValueError("Profil rattaché à un autre calcul")
    actual_encodes = sum(r["encoded_images"] for r in series)
    seconds = sum(r["encode_seconds"] for r in series)
    vram = [p["vram_peak_mib_sampled"] for p in attempts if p.get("vram_peak_mib_sampled") is not None]
    sizes = [p.stat().st_size for kind in ("rows", "maps") for p in (folder / kind).glob("*") if p.is_file()]
    vlm_s = []
    for (mode, task, fmt, layout), rows in groups(joined, ["mode", "experiment", "format", "presentation"]).items():
        measured = [r["vlm_wall_seconds"] for r in rows if r["vlm_status"] == "ok"
                    and r["vlm_wall_seconds"] is not None]
        if measured:
            vlm_s.append(dict(mode=mode, experiment=task, format=fmt, presentation=layout,
                              valid_series=len(measured), median_seconds_per_judgment=median(measured)))
    return dict(distinct_images=len({key for row in series for key in row["encoded_sha256"]}),
                encoded_images=actual_encodes, cache_hits=sum(r["cache_hits"] for r in series),
                aggregate_encode_seconds=seconds, images_per_encode_second=actual_encodes / seconds if seconds else None,
                attempts=attempts, total_attempt_wall_seconds=sum(p.get("wall_seconds", 0) for p in attempts),
                vram_peak_mib_sampled=max(vram, default=None), scoring_seconds=sum(r["wall_seconds"] for r in series),
                bytes_rows_and_maps=sum(sizes), vlm_seconds_per_judgment=vlm_s)


def load_series(folder, allow_partial=False):
    run = read_json(folder / "run.json")
    run_hash = digest(run)
    if not run["series_ids"] or len(set(run["series_ids"])) != len(run["series_ids"]):
        raise ValueError("Liste des séries absente ou ambiguë")
    series = [r for ident in run["series_ids"]
              if (r := committed_row(folder, {"series_id": ident}, run_hash)) is not None]
    expected = len(run["series_ids"])
    if not series or (len(series) < expected and not allow_partial):
        raise ValueError(f"Calcul partiel ({len(series)}/{expected}). Reprendre ou passer --allow-partial.")
    return run, run_hash, series


def report(folder, manifest_path, vlm_run, output, modes, allow_partial=False):
    run, run_hash, series = load_series(folder, allow_partial)
    expected = len(run["series_ids"])
    if run["manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Le manifeste du rapport diffère du manifeste de l'extraction")
    manifest, records, modes, snapshot = load_judgments(manifest_path, vlm_run, modes, run["protocol"]["encoder"])
    if snapshot["partition"] != run["partition"]:
        raise ValueError("Partition des notes VLM incompatible")
    model_name = MODEL_NAMES[snapshot["model"]]
    rows = joined_scores(series, manifest, records, modes, snapshot["blocks"])
    keys = ["format", "orientation", "mode", "presentation"]
    aligned = groups([r for r in rows if r["experiment"] == "alignment"], keys)
    folded = groups([r for r in rows if r["experiment"] == "folds"], keys)
    rules = run["protocol"]["rules"]
    summaries, pairs = alignment(aligned, dict(vlm_score=0, cosine_similarity=rules["cosine_tie"], ncc=rules["ncc_tie"]))
    levels, changes = fold_levels(folded), zoom_changes(rows)
    cost = compute_cost(folder, run_hash, series, rows)
    states = Counter(r["status"] for r in series)
    statuses = Counter(r["vlm_status"] for r in rows)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "bilan.json", dict(partition=run["partition"], planned=expected, completed=len(series),
              score_status=dict(states), vlm_status=dict(statuses), run_sha256=run_hash, vlm_snapshot=snapshot,
              protocol=run["protocol"], alignment=summaries, folds=levels, cost=cost))
    for name, table in (("series", rows), ("classement", summaries), ("paires", pairs),
                        ("niveaux-plis", levels), ("plein-champ-vs-zoom", changes)):
        write_table(output / f"{name}.csv", table)
    with PdfPages(output / "comparaisons.pdf") as pdf:
        plot_alignment(pdf, aligned, model_name)
        plot_folds(pdf, folded, model_name)
        plot_examples(pdf, folder, rows, pairs, model_name)
    text = [f"# Comparaison des embeddings visuels {model_name} et des notes", "",
            f"Partition **{run['partition']}** · **{len(series)}/{expected}** séries calculées · {states['ok']} scores cosinus valides.",
            f"Le journal {model_name} contient {snapshot['complete_lines']} enregistrements à l'instantané du rapport.", "",
            "Les figures comparent les candidats pTVreg à leur TRE, puis les compressions à leur témoin apparié. "
            "Les statuts et les effectifs figurent dans les CSV. Les intervalles rééchantillonnent les patients.",
            "Les comparaisons des plis mesurent la réaction à une compression. La présence de Jacobien négatif "
            "sur une coupe est géométrique et l'identification visuelle reste à vérifier.", "",
            f"{cost['distinct_images']} images distinctes parmi {cost['encoded_images']} encodages. "
            f"Les sorties par série et les cartes occupent {cost['bytes_rows_and_maps'] / 2**20:.1f} Mio.", "",
            "[Figures et exemples locaux](comparaisons.pdf) · [Données par série](series.csv) · "
            "[Classements appariés](classement.csv) · [Bilan et profil](bilan.json)"]
    (output / "LIRE_RESULTATS.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return dict(planned=expected, completed=len(series), scores=dict(states), judgments=dict(statuses),
                output=str(output))


def compare_encoders(root, partition, models, output):
    """Compare les scores cosinus sur les séries valides chez tous les encodeurs."""
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("Choisir au moins deux encodeurs distincts")
    reference, results, costs = None, {}, {}
    for model in models:
        folder = (root if model == "qwen" else root / model) / partition
        run, run_hash, series = load_series(folder)
        if run["protocol"]["encoder"].get("model", "qwen") != model or run["partition"] != partition:
            raise ValueError(f"Provenance inattendue pour {model}")
        common_protocol = {k: run[k] for k in (
            "manifest_sha256", "companion_sha256", "input_sha256", "series_ids",
        )}
        common_protocol["rules"] = run["protocol"]["rules"]
        if reference is not None and common_protocol != reference:
            raise ValueError(f"Entrées ou règles différentes pour {model}")
        reference = common_protocol
        results[model] = unique(series, "series_id")
        costs[model] = compute_cost(folder, run_hash, series, [])

    original = list(results[models[0]].values())
    matched = [r for r in original if all(results[m][r["series_id"]]["cosine_similarity"] is not None
                                          for m in models)]
    rank_groups = groups([r for r in matched if r["experiment"] == "alignment"], ["format", "orientation"])
    rankings = []
    for (fmt, plane), rows in rank_groups.items():
        pairs = [(a, b) for group in groups(rows, ["case"]).values()
                 for a, b in combinations(sorted(group, key=lambda x: x["tre"]), 2)
                 if b["tre"] - a["tre"] > TRE_TIE_MM + 1e-12]
        for model in models:
            by_case = defaultdict(list)
            counts = Counter()
            for a, b in pairs:
                first, second = (results[model][r["series_id"]] for r in (a, b))
                verdict = compare_pair(first, second, "cosine_similarity", reference["rules"]["cosine_tie"])
                counts[verdict] += 1
                by_case[a["case"]].append(verdict == "correct")
            rankings.append(dict(model=model, format=fmt, orientation=plane, n=len(pairs),
                                 **{v: counts[v] for v in ("correct", "tie", "inverted")},
                                 patient_rate=bootstrap(by_case)))

    levels = []
    for (fmt, plane, level), rows in groups([r for r in matched if r["experiment"] == "folds"],
                                           ["format", "orientation", "target_mm3"]).items():
        for model in models:
            by_case = defaultdict(list)
            for row in rows:
                by_case[row["case"]].append(results[model][row["series_id"]]["cosine_distance"])
            levels.append(dict(model=model, format=fmt, orientation=plane, target_mm3=level,
                               series=len(rows), fold_intersected=sum(r["fold_hit_slices"] > 0 for r in rows),
                               cosine_distance=bootstrap(by_case)))
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "classement-commun.csv", rankings)
    write_table(output / "niveaux-plis-communs.csv", levels)
    result = dict(models=list(models), partition=partition, planned_series=len(original),
                  common_valid_series=len(matched), ranking=rankings, folds=levels, cost=costs,
                  manifest_sha256=reference["manifest_sha256"],
                  companion_sha256=reference["companion_sha256"], rules=reference["rules"])
    write_json(output / "bilan.json", result)
    return dict(models=list(models), common_valid_series=len(matched), output=str(output))


def main(argv=None):
    os.umask(0o077)
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "compare":
        cli = argparse.ArgumentParser(description="Comparaison appariée des encodeurs visuels")
        cli.add_argument("--root", type=Path, required=True)
        cli.add_argument("--partition", choices=("pilot", "exploratory"), required=True)
        cli.add_argument("--encoders", nargs="+", choices=VISUAL_SHAPES, required=True)
        cli.add_argument("--output", type=Path, required=True)
        args = cli.parse_args(argv[1:])
        print(json.dumps(compare_encoders(args.root, args.partition, args.encoders, args.output), indent=2))
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--embeddings", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--vlm-run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--modes", nargs="+")
    cli.add_argument("--allow-partial", action="store_true")
    args = cli.parse_args(argv)
    print(json.dumps(report(args.embeddings, args.manifest, args.vlm_run, args.output, args.modes,
                            args.allow_partial), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
