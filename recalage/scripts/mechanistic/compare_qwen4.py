"""Compare les prédictions hors patient de Qwen4 et des six encodeurs de référence."""

import argparse
import os
from itertools import product
from math import isclose
from pathlib import Path

from common import digest, read_json, write_json
from scripts.mechanistic.analyze import csv_table, read_predictions
from scripts.mechanistic.evaluation import bootstrap_patients, grouped, summarize
from scripts.mechanistic.report import primary

REFERENCES = ("qwen", "gemma", "minicpm", "nemotron", "tencent", "muse")
STAGE = "llm_visual_input"
SECTIONS = tuple(product(("controlled", "vlm_native"), ("alignment", "folds")))


def load_model(root, model):
    folder = root / "evaluation" / model
    protocol = read_json(folder / "evaluation.json")
    summary = read_json(folder / "bilan.json")
    if protocol["missing"] or summary["planned"] != summary["scored"]:
        raise ValueError(f"{model} : évaluation incomplète dans {folder}")
    if STAGE not in summary["stages"] or (protocol["stages"] and STAGE not in protocol["stages"]):
        raise ValueError(f"{model} : sortie du projecteur absente de l'évaluation")
    identity = {k: protocol[k] for k in ("dataset", "config", "code")}
    identity["examples"] = summary["planned"]
    sections = {}
    for regime, task in SECTIONS:
        branch = digest([STAGE, task, regime])[:20]
        if branch not in summary["branches"]:
            continue
        path = folder / "experiments" / branch / "predictions.jsonl.gz"
        for row in read_predictions(path):
            name = row["method"]
            if primary(row) and not (regime == "controlled" and row["label"] == "witness"):
                name = "probe"
            elif (regime, task) != ("controlled", "alignment") or not (
                name == "legacy_cosine" and row["format"] == "coupe16" and row["target"] == "tre_visible_mm"
            ):
                continue
            section = sections.setdefault((regime, task, name), {})
            if row["key"] in section:
                raise ValueError(f"{model} : prédiction en double dans {path}")
            section[row["key"]] = row
    return identity, sections


def shared_rows(sections, section):
    available = {model: data.get(section, {}) for model, data in sections.items()}
    shared = sorted(set.intersection(*(set(rows) for rows in available.values())))
    common = {model: [rows[k] for k in shared] for model, rows in available.items()}
    for matches in zip(*common.values(), strict=True):
        for field in ("case", "actual", "parent", "label", "family", "format"):
            if any(row[field] != matches[0][field] for row in matches[1:]):
                raise ValueError(f"Vérité terrain incompatible pour {matches[0]['key']} ({field})")
    return common, {model: len(rows) for model, rows in available.items()}


def within_fold_pairs(common):
    cohort = common["qwen4"]
    groups = grouped(
        [r for r in cohort if r["format"] == "plein_champ" and r["family"] == "factorial"],
        lambda r: (r["case"], tuple(r["parent"])),
    )
    matched = [(key, list(product(
        (r["key"] for r in rows if r["label"] == "positive"),
        (r["key"] for r in rows if r["label"] == "hard_negative"),
    ))) for key, rows in groups.items()]
    values = {}
    for model, rows in common.items():
        scores = {r["key"]: r["score"] for r in rows}
        outcomes = {}
        for (case, _), pairs in matched:
            for positive, negative in pairs:
                delta = scores[positive] - scores[negative]
                outcome = 0.5 if isclose(delta, 0, abs_tol=1e-8, rel_tol=0) else float(delta > 0)
                outcomes.setdefault(case, []).append(outcome)
        values[model] = {case: sum(v) / len(v) for case, v in outcomes.items()}
    support = {"pairs": sum(len(pairs) for _, pairs in matched),
               "matched_groups": sum(bool(pairs) for _, pairs in matched)}
    return values, support


def contrasts(values, config, **header):
    out = []
    for model, reference in values.items():
        if model == "qwen4":
            continue
        candidate = values["qwen4"]
        patients = sorted(case for case in candidate.keys() & reference.keys()
                          if candidate[case] is not None and reference[case] is not None)
        intervals = {
            "qwen4": bootstrap_patients({k: candidate[k] for k in patients}, config),
            "reference": bootstrap_patients({k: reference[k] for k in patients}, config),
            "delta": bootstrap_patients({k: candidate[k] - reference[k] for k in patients}, config),
        }
        out.append(dict(**header, model=model, patients=len(patients),
                        **{f"{name}_{k}": stats[k] for name, stats in intervals.items()
                           for k in ("mean", "low", "high")}))
    return out


def compare(candidate, reference, references):
    identity, qwen4 = load_model(candidate, "qwen4")
    sections = {"qwen4": qwen4}
    for model in references:
        before, data = load_model(reference, model)
        if before != identity:
            different = ", ".join(k for k in identity if identity[k] != before[k])
            raise ValueError(f"{model} et Qwen4 ont des protocoles incompatibles ({different})")
        sections[model] = data
    config = identity["config"]
    comparisons, coverage = [], []
    for regime, task, method in [(*s, "probe") for s in SECTIONS] + [
        ("controlled", "alignment", "legacy_cosine")
    ]:
        common, available = shared_rows(sections, (regime, task, method))
        cohort = common["qwen4"]
        header = dict(regime=regime, task=task, method=method, examples=len(cohort))
        coverage.append(dict(**header, available=available, cases=sorted({r["case"] for r in cohort})))
        if not cohort:
            continue
        kind = "binary" if task == "folds" else "regression"
        per_case = {m: summarize(rows, kind, config)["per_patient"] for m, rows in common.items()}
        metrics = ("auroc", "auprc") if task == "folds" else ("ranking", "mae")
        for metric in metrics:
            if method == "legacy_cosine" and metric == "mae":
                continue
            values = {model: {case: stats.get(metric) for case, stats in cases.items()}
                      for model, cases in per_case.items()}
            comparisons.extend(contrasts(values, config, **header, metric=metric))
        if (regime, task) == ("controlled", "folds"):
            values, support = within_fold_pairs(common)
            comparisons.extend(contrasts(values, config, **header, metric="within_fold_pair", **support))
    if not comparisons:
        raise ValueError("Aucune prédiction comparable sur des entrées communes")
    return dict(models=list(sections), dataset=identity["dataset"], evaluation_code=identity["code"],
                confidence=config["confidence"], stage=STAGE, coverage=coverage, comparisons=comparisons)


def main():
    project = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32")).expanduser() / "runs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=project / "embeddings-mecanistes-qwen4-20261204")
    parser.add_argument("--reference", type=Path, default=project / "embeddings-mecanistes-20261204")
    parser.add_argument("--references", choices=REFERENCES, nargs="+", default=REFERENCES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.candidate, args.reference, args.references)
    output = args.output or args.candidate / "comparatif-qwen4"
    write_json(output / "bilan.json", result)
    tmp = output / "comparatif-apparie.csv.tmp"
    csv_table(tmp, result["comparisons"])
    tmp.replace(output / "comparatif-apparie.csv")
    print(f"{len(result['comparisons'])} comparaisons écrites dans {output}")


if __name__ == "__main__":
    main()
