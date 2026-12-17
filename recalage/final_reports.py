"""Illustrate exact benchmark inputs and summarize results on the authorized station."""

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from scipy.stats import spearmanr

from common import read_json, write_json
from final_engine import MODELS

LAYOUTS = {
    "single": "CT candidat seul",
    "fusion": "Fusion rouge / cyan",
    "side": "Fixe et candidat côte à côte",
    "separate": "Fixe et candidat en fichiers distincts",
    "ab": "Préférence A/B sur deux fusions",
}
BLOCKS = {
    "core": "Socle pTVreg",
    "curve": "Compressions graduées",
    "color": "Gris et RGB",
    "layout": "Disposition",
    "density": "Densité",
    "placement": "Placement des 16 coupes",
    "grouping": "Groupement",
    "order": "Ordre",
    "labels": "Repères dans le message",
    "prompt": "Consigne",
    "pairwise": "Préférence A/B",
    "zoom": "Zoom avec localisation fournie",
    "extreme": "Contrôle historique extrême",
}
TRE_TIE_MM = 0.05


def atlas(manifest_path, output):
    rows = read_json(manifest_path)["rows"]
    case = min(r["case"] for r in rows)
    groups = defaultdict(list)
    for row in rows:
        for block in row["blocks"]:
            if row["case"] != case and (block != "core" or row["task"] != "plausibility"):
                continue
            key = (
                block,
                row["orientation"],
                row["layout"],
                row["window"],
                row["mosaic"],
                len(row["indices"]),
                bool(row["labels"]),
                row["rubric"],
                bool(row["center"]),
                row["indices"] != sorted(row["indices"]),
                block == "curve" and row["variant"] == "control",
                row.get("placement", "") if block == "placement" else "",
            )
            groups[key].append(row)
    examples = []
    for key, options in sorted(
        groups.items(), key=lambda item: (list(BLOCKS).index(item[0][0]), *item[0][1:])
    ):
        if key[0] == "core" and options[0]["task"] == "plausibility":
            example = max(
                options,
                key=lambda r: (
                    len(r["reference"][0]["hit_indices"]),
                    r["reference"][0]["largest_mm3"],
                ),
            )
        else:
            example = next(
                (r for r in options if r["reference"][0].get("target_mm3") == 900), options[0]
            )
        examples.append((key, example))
    output.parent.mkdir(parents=True, exist_ok=True)
    toc_pages = (len(examples) + 29) // 30
    with PdfPages(output) as pdf:
        for part in range(toc_pages):
            fig = plt.figure(figsize=(11.7, 8.3))
            fig.text(0.07, 0.92, "Atlas des entrées VLM · Sommaire", fontsize=22, weight="bold")
            fig.text(
                0.07,
                0.875,
                "CT réels de la station · Axial et coronal · Une orientation par requête",
                fontsize=12,
            )
            fig.text(
                0.07,
                0.85,
                "Convention radiologique · Droite du patient à gauche · Antérieur en haut en axial · Tête en haut en coronal",
                fontsize=9,
            )
            for i, (key, row) in enumerate(
                examples[part * 30 : (part + 1) * 30], toc_pages + 1 + part * 30
            ):
                fig.text(
                    0.07,
                    0.83 - 0.024 * (i - toc_pages - 1 - part * 30),
                    f"{i:03d}    {describe(key, row)}",
                    fontsize=8,
                )
            pdf.savefig(fig)
            plt.close(fig)
        for page, (key, row) in enumerate(examples, toc_pages + 1):
            fig = plt.figure(figsize=(11.7, 8.3))
            fig.text(
                0.06,
                0.94,
                f"{page:03d}  {BLOCKS[key[0]]} · {row['orientation']}",
                fontsize=20,
                weight="bold",
            )
            fig.text(0.06, 0.897, describe(key, row), fontsize=9)
            fig.text(
                0.06,
                0.871,
                f"Cas {row['case']} · {row['variant']} · Indices natifs : "
                + ", ".join(map(str, row["indices"])),
                fontsize=8,
            )
            fig.text(0.06, 0.846, "Fenêtres R, V, B (HU)  " + str(row["windows_hu"]), fontsize=8)
            ref = row["reference"][0]
            if row["task"] == "plausibility" and ref.get("j_negative"):
                fig.text(
                    0.06,
                    0.824,
                    f"J < 0 dans {len(ref['hit_indices'])}/{len(row['indices'])} coupes · "
                    f"Plus grand foyer {ref['largest_mm3']:.0f} mm³ · Relecture visuelle distincte",
                    fontsize=8,
                )
            n = len(row["files"])
            cols = min(n, 4 if row["layout"] in ("side", "ab") else 8)
            lines = (n + cols - 1) // cols
            grid = fig.add_gridspec(
                lines,
                cols,
                left=0.055,
                right=0.945,
                top=0.81,
                bottom=0.12,
                wspace=0.025,
                hspace=0.23,
            )
            for i, item in enumerate(row["files"]):
                ax = fig.add_subplot(grid[i // cols, i % cols])
                with Image.open(manifest_path.parent / item["file"]) as image:
                    ax.imshow(image)
                ax.set_axis_off()
                label = row["labels"][i] if row["labels"] else f"Fichier {i + 1}"
                ax.set_title(
                    f"{label} · {item['size'][0]} × {item['size'][1]}", fontsize=6, pad=1.5
                )
            fig.text(0.06, 0.086, fill(row["prompt"], 147), fontsize=7, va="top")
            pdf.savefig(fig)
            plt.close(fig)
    return len(examples) + toc_pages


def describe(key, row):
    qualifiers = ["mosaïque" if row["mosaic"] else f"{len(row['files'])} fichiers"]
    if row["labels"]:
        qualifiers.append("repères")
    if row["center"]:
        qualifiers.append("zoom")
    if row["rubric"]:
        qualifiers.append("barème")
    if row["indices"] != sorted(row["indices"]):
        qualifiers.append("mélangé")
    if key[0] == "curve":
        qualifiers.append("témoin" if row["variant"] == "control" else "compression locale")
    if key[0] == "placement":
        qualifiers.append(
            "volume entier" if row["placement"] == "full_volume" else "masque pulmonaire"
        )
    return (
        f"{BLOCKS[key[0]]} · {row['orientation']} · {LAYOUTS[row['layout']]} · {row['window']} · "
        + ", ".join(qualifiers)
    )


def read_results(folder):
    for path in sorted(folder.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            seen = set()
            for line in handle:
                record = json.loads(line)
                if record["id"] in seen:
                    raise ValueError(f"Duplicate result in {path}")
                seen.add(record["id"])
                yield record


def bootstrap(by_patient):
    values = np.array([np.mean(v) for v in by_patient.values() if len(v)], dtype=float)
    if not len(values):
        return dict(n=0, mean=None, ci95=None)
    rng = np.random.default_rng(32026)
    samples = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return dict(
        n=len(values),
        mean=float(values.mean()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist() if len(values) > 1 else None,
    )


def align_pairs(rows):
    by_case = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r["tre"] is not None:
            by_case[r["case"]].append(r)
    totals, correct = Counter(), defaultdict(list)
    for case, points in by_case.items():
        for a, b in combinations(points, 2):
            delta = a["tre"] - b["tre"]
            score = a["score"] - b["score"]
            verdict = (
                "quasi_equal_tre"
                if abs(delta) <= TRE_TIE_MM
                else "equal_score"
                if not score
                else "correct"
                if delta * score < 0
                else "inverted"
            )
            totals[verdict] += 1
            if verdict != "quasi_equal_tre":
                correct[case].append(float(verdict == "correct"))
    return dict(counts=dict(totals), correctness=bootstrap(correct))


def save_scatter(rows, feature, output, title, xlabel):
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = [r for r in rows if r["status"] == "ok" and r[feature] is not None]
    for case in sorted({r["case"] for r in plotted}):
        points = [r for r in plotted if r["case"] == case]
        x = np.array([r[feature] for r in points])
        y = np.array([r["score"] for r in points])
        ax.scatter(x, y, s=24, alpha=0.72, label=f"Cas {case}")
    if plotted:
        x = np.array([r[feature] for r in plotted])
        y = np.array([r["score"] for r in plotted])
        if len(np.unique(x)) > 1:
            unique = np.linspace(x.min(), x.max(), 60)
            ax.plot(
                unique,
                np.polyval(np.polyfit(x, y, 1), unique),
                color="0.35",
                alpha=0.7,
                label="Droite descriptive",
            )
        ax.legend(fontsize=7, ncol=3)
    ax.set(xlabel=xlabel, ylabel="Note VLM /100", ylim=(-3, 103), title=title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_detection(bins, output, title):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for level, sample in bins.items():
        summary = sample["detected"]
        if not summary["n"]:
            continue
        x, y, interval = sample["median_measured_fraction"], summary["mean"], summary["ci95"]
        ax.scatter(x, y, s=30)
        if interval:
            ax.vlines(x, *interval, alpha=0.55)
        ax.annotate(
            f"{level} mm³ · n={summary['n']}",
            (x, y),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=7,
        )
    ax.set(
        xlabel="Fraction pulmonaire avec J < 0 (médiane par niveau)",
        ylabel="Proportion détectée",
        ylim=(-0.06, 1.12),
        title=title,
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def paired_effects(points):
    """One factor at a time. Average differences within a patient before inference."""
    fields = (
        "orientation",
        "mode",
        "window",
        "layout",
        "count",
        "mosaic",
        "labels",
        "ordered",
        "rubric",
        "zoom",
        "placement",
    )
    blocks = dict(
        window="color",
        layout="layout",
        count="density",
        mosaic="grouping",
        labels="labels",
        ordered="order",
        rubric="prompt",
        zoom="zoom",
        placement="placement",
    )
    results = []
    for factor in fields:
        matches = defaultdict(dict)
        other = [k for k in fields if k != factor]
        for row in points:
            if row["status"] != "ok" or (
                factor in blocks and blocks[factor] not in row["blocks"].split("|")
            ):
                continue
            key = tuple(row[k] for k in ("case", "variant", "site", "model", "task", *other))
            matches[key][row[factor]] = row
        effects = defaultdict(lambda: defaultdict(list))
        for variants in matches.values():
            for left, right in combinations(sorted(variants), 2):
                a, b = variants[left], variants[right]
                group = (left, right, a["model"], a["task"], *(a[k] for k in other))
                effects[group][a["case"]].append(b["score"] - a["score"])
        for (left, right, model, task, *fixed), data in effects.items():
            results.append(
                dict(
                    factor=factor,
                    reference=left,
                    comparison=right,
                    model=model,
                    task=task,
                    fixed=dict(zip(other, fixed, strict=True)),
                    difference_right_minus_left=bootstrap(data),
                )
            )
    return results


def report(manifest_path, results, output, *, model_modes=None):
    manifest = read_json(manifest_path)
    run = read_json(results / "run.json")
    rows = {
        r["id"]: r
        for r in manifest["rows"]
        if r["partition"] == run["partition"]
        and (not run["blocks"] or set(r["blocks"]).intersection(run["blocks"]))
    }
    records = {(r["input"], r["model"], r["requested_mode"]): r for r in read_results(results)}
    output.mkdir(parents=True, exist_ok=True)
    points, ab = [], []
    planned_modes = model_modes if model_modes is not None else {m: model[2] for m, model in MODELS.items()}
    for i, row in rows.items():
        for model, modes in planned_modes.items():
            for mode in modes:
                result = records.get((i, model, mode), {})
                answer = result.get("answer", {})
                ref = row["reference"][0]
                common = dict(
                    input=i,
                    case=row["case"],
                    model=model,
                    mode=mode,
                    orientation=row["orientation"],
                    blocks="|".join(row["blocks"]),
                    task=row["task"],
                    variant=row["variant"],
                    layout=row["layout"],
                    window=row["window"],
                    count=len(row["indices"]),
                    mosaic=row["mosaic"],
                    zoom=bool(row["center"]),
                    labels=bool(row["labels"]),
                    rubric=row["rubric"],
                    ordered=row["indices"] == sorted(row["indices"]),
                    placement=row.get("placement", "full_volume"),
                    status=result.get("status", "missing"),
                    time=result.get("wall_seconds"),
                    prompt_tokens=result.get("prompt_tokens"),
                    output_tokens=result.get("output_tokens"),
                    score=answer.get("score"),
                    defect=answer.get("defect"),
                    reason=answer.get("reason"),
                )
                if row["task"] == "pairwise":
                    a, b = [r["tre"] for r in row["reference"]]
                    expected = "tie" if abs(a - b) <= TRE_TIE_MM else "A" if a < b else "B"
                    ab.append(
                        dict(
                            **common,
                            choice=answer.get("choice"),
                            expected=expected,
                            tre_A=a,
                            tre_B=b,
                        )
                    )
                else:
                    points.append(
                        dict(
                            **common,
                            tre=ref.get("tre"),
                            fraction=ref.get("fraction"),
                            lung_reference_verified=row["case"] != 10
                            or bool(ref.get("lung_reference_mask_sha256")),
                            hits=len(ref.get("hit_indices", ())),
                            site=row["site"] if "zoom" in row["blocks"] else ref.get("site"),
                            target_mm3=ref.get("target_mm3"),
                            largest_mm3=ref.get("largest_mm3"),
                            visibility=ref.get("visibility"),
                        )
                    )
    for name, data in [("points", points), ("pairwise", ab)]:
        if data:
            with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    metrics, groups = {}, defaultdict(list)
    for r in points + ab:
        for block in r["blocks"].split("|"):
            groups[r["model"], r["mode"], r["orientation"], r["task"], block].append(r)
    for (model, mode, orientation, task, block), subset in groups.items():
        name = f"{model}-{mode}-{orientation}-{task}-{block}"
        valid = [r for r in subset if r["status"] == "ok"]
        m = dict(status=dict(Counter(r["status"] for r in subset)))
        for cost in ("time", "prompt_tokens", "output_tokens"):
            values = [r[cost] for r in valid if r[cost] is not None]
            m["median_" + cost] = float(np.median(values)) if values else None
        if task == "alignment" and block == "core":
            m.update(align_pairs(subset))
            x = [r["tre"] for r in valid]
            y = [r["score"] for r in valid]
            m["spearman_score_vs_tre"] = (
                float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
            )
            if valid:
                save_scatter(
                    subset,
                    "tre",
                    output / f"{name}.png",
                    f"{model} {mode} · {orientation}",
                    "TRE (mm)",
                )
        if task == "plausibility" and block == "curve":
            controls = {r["case"]: r["score"] for r in valid if r["variant"] == "control"}
            bins = {}
            for target in sorted({r["target_mm3"] for r in subset if r["target_mm3"] is not None}):
                sample = [r for r in valid if r["target_mm3"] == target]
                detection, delta = defaultdict(list), defaultdict(list)
                for r in sample:
                    detection[r["case"]].append(float(r["defect"] == "yes"))
                    if r["case"] in controls:
                        delta[r["case"]].append(r["score"] - controls[r["case"]])
                bins[target] = dict(
                    detected=bootstrap(detection),
                    delta=bootstrap(delta),
                    n_requests=len(sample),
                    no_sampled_hit=sum(not r["hits"] for r in sample),
                    uncertain=sum(r["defect"] == "uncertain" for r in sample),
                    median_measured_fraction=float(np.median([r["fraction"] for r in sample]))
                    if sample
                    else None,
                )
            m["targets_mm3"] = bins
            m["witness_detection"] = dict(
                Counter(r["defect"] for r in valid if r["variant"] == "control")
            )
            if valid:
                save_scatter(
                    subset,
                    "fraction",
                    output / f"{name}.png",
                    f"{model} {mode} · {orientation}",
                    "Fraction pulmonaire avec J < 0",
                )
                plot_detection(
                    bins, output / f"{name}-detection.png", f"{model} {mode} · {orientation}"
                )
        if task == "plausibility" and block == "core":
            m["detection_by_fold_and_coverage"] = dict(
                Counter(
                    f"{'fold' if r['fraction'] else 'no_fold'}|{'hit' if r['hits'] else 'no_hit'}|{r['defect']}"
                    for r in valid
                )
            )
        if block == "placement":
            m["by_placement"] = {}
            for arm in ("full_volume", "lung_mask"):
                group = [r for r in subset if r["placement"] == arm]
                ok = [r for r in group if r["status"] == "ok"]
                counts = dict(status=dict(Counter(r["status"] for r in group)))
                if task == "alignment":
                    counts.update(align_pairs(group))
                else:
                    counts["unverified_fold_reference"] = sum(
                        not r["lung_reference_verified"] for r in ok
                    )
                    counts["detection_by_fold_and_coverage"] = dict(
                        Counter(
                            f"{'fold' if r['fraction'] else 'no_fold'}|{'hit' if r['hits'] else 'no_hit'}|{r['defect']}"
                            for r in ok
                            if r["lung_reference_verified"]
                        )
                    )
                m["by_placement"][arm] = counts
        if task == "pairwise":
            m["table"] = dict(Counter(f"{r['expected']} → {r['choice']}" for r in valid))
            pairs = defaultdict(list)
            for r in valid:
                if r["expected"] != "tie":
                    pairs[r["case"], tuple(sorted(r["variant"]))].append(r)
            m["both_orders_correct"] = sum(
                len(pair) == 2 and all(r["choice"] == r["expected"] for r in pair)
                for pair in pairs.values()
            )
            m["both_orders_valid"] = sum(len(pair) == 2 for pair in pairs.values())
        metrics[name] = m
    write_json(
        output / "summary.json",
        dict(
            partition=run["partition"],
            quasi_equal_tre_mm=TRE_TIE_MM,
            groups=metrics,
            paired_effects=paired_effects(points),
        ),
    )
