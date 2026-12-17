"""Restitution du benchmark, à partir des prédictions et métadonnées figées."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import precision_recall_curve, roc_curve

from common import digest, read_json, write_json
from scripts.embedding_encoder import judge_assets
from scripts.embedding_report import journal_snapshot
from scripts.mechanistic.analyze import csv_table, read_predictions
from scripts.mechanistic.evaluation import (
    bootstrap_patients,
    grouped,
    mean_present,
    summarize,
)
from scripts.mechanistic.storage import read_panel

MODEL_NAMES = dict(qwen="Qwen", gemma="Gemma", minicpm="MiniCPM", nemotron="Nemotron",
                   tencent="Tencent WeMM-Ecom", muse="Muse Glimmer", qwen4="Qwen4 35B-A3B")


def primary(p, *, include_ablation=False):
    task = p["task"]
    if p["regime"] == "controlled" and not include_ablation:
        formats = {"coupe16"} if task == "alignment" else {"plein_champ","focus3_full"}
        if p.get("format") not in formats:
            return False
    return (p["stage"] == "llm_visual_input" and p["method"] == "raw_linear_controlled"
            and p["family_holdout"] is None and
            ((task == "alignment" and p["target"] == "tre_visible_mm" and
              p["mode"] == ("single" if p["regime"] == "vlm_native" else "paired"))
             or (task == "folds" and p["target"] == "label" and p["mode"] == "single")))


def frozen_judgments(dataset, examples, vlm_root, models, target):
    """Conserve les statuts et verdicts exacts, sans importer les justifications."""
    identifiers = {k: set() for k in ("pilot", "exploratory")}
    for r in examples:
        if r["regime"] == "vlm_native" and r["source_partition"]:
            identifiers[r["source_partition"]].update(k for k in (r["vlm_id"], r["vlm_control_id"]) if k)
    identities = dict(models=list(models), ids={p: digest(sorted(v)) for p,v in identifiers.items()})
    if target.exists():
        existing = read_json(target)
        before = existing["selection"]
        if before["ids"] != identities["ids"] or not set(models) <= set(before["models"]):
            raise ValueError("Instantané de jugements incompatible")
        return existing
    data = {}
    for part, selection in identifiers.items():
        if not selection:
            continue
        folder = vlm_root / part
        if not (folder / "run.json").is_file():
            continue
        run = read_json(folder / "run.json")
        prepared = read_json(dataset / f"source-{part}.json")["manifests"][0]
        if run["manifest_sha256"] != prepared:
            raise ValueError(f"Le journal {part} ne correspond pas au manifeste visuel")
        data[part] = {}
        for model in models:
            inv = run["inventory"].get(model)
            if inv is None:
                continue
            raw, snapshot = journal_snapshot(folder / f"{model}.jsonl")
            modes = inv["modes"]
            assets = inv["model_digest"] if model == "qwen" else judge_assets(inv)
            notes, seen = [], set()
            for line in raw.splitlines():
                r = json.loads(line)
                ident, mode = r["input"], r["requested_mode"]
                if ident not in selection:
                    continue
                if (ident, mode) in seen or model != r["model"] or mode not in modes:
                    raise ValueError(f"Jugement ambigu {model}/{mode}")
                seen.add((ident, mode))
                answer = r.get("answer") if r["status"] == "ok" else {}
                if answer and r["effective_mode"] != mode:
                    raise ValueError(f"Jugement dans un mode différent {model}/{mode}")
                note = answer.get("score")
                if note is not None and (type(note) is not int or not 0 <= note <= 100):
                    raise ValueError(f"Note invalide {model}/{mode}")
                notes.append(dict(id=ident, mode=mode, status=r["status"], score=note, defect=answer.get("defect")))
            data[part][model] = dict(snapshot=snapshot, modes=modes, notes=notes, assets=assets)
    result = dict(selection=identities, partitions=data)
    write_json(target, result)
    return result


def verdict_rates(rows, config):
    """Compare des décisions binaires au point de fonctionnement observé."""
    summary = summarize(rows, "binary", config)
    rates = {k:summary["macro"].get(k) for k in ("sensitivity", "specificity", "fpr", "balanced_accuracy")}
    return dict(macro=rates, counts={k:summary["micro"].get(k, 0) for k in ("tp", "fp", "tn", "fn")})


def compare_vlms(snapshot, examples, all_predictions, config, features):
    output = []
    for model, p in all_predictions.items():
        primary_rows = {r["key"]: r for r in p if primary(r) and r["regime"] == "vlm_native"}
        pairs = []
        path = features / model / "encoder.json"
        encoder = read_json(path) if path.is_file() else {}
        identity = encoder.get("judge_digest" if model == "qwen" else "judge_assets")
        index = {}
        for part, group in snapshot["partitions"].items():
            if model in group:
                if identity is not None and group[model]["assets"] == identity:
                    index[part] = {(r["id"],r["mode"]): r for r in group[model]["notes"]}
                else:
                    output.append(dict(model=model, partition=part, status="projector_identity_unverified"))
        for row in examples:
            pred = primary_rows.get(row["key"])
            part = row.get("source_partition")
            if not pred or part not in index or not row["vlm_id"]:
                continue
            for mode in snapshot["partitions"][part][model]["modes"]:
                note = index[part].get((row["vlm_id"], mode))
                score, status = (None, "missing") if note is None else (note["score"], note["status"])
                defect = None if note is None else note["defect"]
                pairs.append(dict(model=model, mode=mode, key=row["key"], case=row["case"], parent=row["parent"],
                                  task=row["task"], actual=pred["actual"], vlm_note=score, vlm_status=status,
                                  label=row["label"],
                                  vlm_defect=defect, probe_score=pred["score"], probe_threshold=pred["threshold"]))
        for (task, mode), group in grouped(pairs, lambda r: (r["task"], r["mode"])).items():
            calls = dict(planned=len(group), statuses={k:len(v) for k,v in grouped(group,lambda r:r["vlm_status"]).items()})
            if task == "alignment":
                valid = [r for r in group if r["vlm_note"] is not None]
                p = summarize([{**r, "score": r["probe_score"]} for r in valid], "regression", config)
                q = summarize([{**r, "score": 100-r["vlm_note"], "calibrated": False} for r in valid], "regression", config)
                output.append(dict(model=model, mode=mode, task=task, common=len(valid), **calls,
                                   probe_ranking=p["macro"].get("ranking"), vlm_ranking=q["macro"].get("ranking")))
            else:
                valid = [r for r in group if r["vlm_defect"] in ("yes","no") and r["probe_threshold"] is not None]
                decisions = [(r["vlm_defect"]=="yes", r["probe_score"]>=r["probe_threshold"]) for r in valid]
                vlm = [{**r, "score": int(y), "threshold": .5} for r, (y, _) in zip(valid, decisions)]
                probe = [{**r, "score": int(y), "threshold": .5} for r, (_, y) in zip(valid, decisions)]
                output.append(dict(model=model, mode=mode, task=task, common=len(valid), **calls,
                                   uncertain=sum(r["vlm_defect"] == "uncertain" for r in group),
                                   common_labels={k:len(v) for k,v in grouped(valid,lambda r:r["label"]).items()},
                                   disagree=sum(a != b for a,b in decisions),
                                   vlm_taux=verdict_rates(vlm,config), probe_taux=verdict_rates(probe,config)))
    return output


def matching_table(score_dirs, examples):
    """Lit les erreurs physiques conservées par paire et les regroupe par patient."""
    data = []
    for model, folder in score_dirs.items():
        for row in examples:
            if row["task"] != "alignment" or row["regime"] != "controlled":
                continue
            key = row["key"]
            path = folder / "rows" / key[:2] / f"{key}.json"
            if path.exists():
                for stage in read_json(path)["stages"]:
                    for m in stage["matching"]:
                        data.append(dict(model=model, stage=stage["stage"], case=row["case"], key=key, format=row["format"],
                                         orientation=row["orientation"], **m))
    result = []
    for (model, stage, case, fmt), rows in grouped(data, lambda r: (r["model"],r["stage"],r["case"],r["format"])).items():
        for method in ("global_mm", "local_mm", "identity_mm", "oracle_grid_mm"):
            errors = np.array([r[method] for r in rows if r[method] is not None])
            if len(errors):
                result.append(dict(model=model, stage=stage, case=case, format=fmt, method=method, n=len(errors),
                                   median_mm=float(np.median(errors)), mean_mm=float(errors.mean()),
                                   p90_mm=float(np.quantile(errors,.9)), p95_mm=float(np.quantile(errors,.95)),
                                   pck1=float(np.mean(errors<=1)), pck2=float(np.mean(errors<=2)),
                                   pck5=float(np.mean(errors<=5)), mutual=mean_present([r["mutual"] for r in rows])))
    return data, result


def intercomparison(all_predictions, config):
    rows = []
    if not all_predictions:
        return rows
    for regime, task in (("controlled","alignment"),("vlm_native","alignment"),("controlled","folds"),("vlm_native","folds")):
        values = {m: {r["key"]: r for r in preds if primary(r) and r["regime"] == regime and r["task"] == task
                      and (task != "folds" or regime != "controlled" or r["label"] != "witness")}
                  for m, preds in all_predictions.items()}
        common = set.intersection(*(set(v) for v in values.values()))
        if not common:
            rows.append(dict(regime=regime, task=task, common=0, models=list(values)))
            continue
        metric = "auroc" if task == "folds" else "ranking"
        sides = {m: summarize([data[i] for i in sorted(common)], "binary" if task=="folds" else "regression", config)
                 for m, data in values.items()}
        for m, data in sides.items():
            differences = {}
            if "qwen" in sides and m != "qwen":
                a, b = sides["qwen"]["per_patient"], data["per_patient"]
                differences = bootstrap_patients({k: b[k][metric]-a[k][metric] for k in set(a)&set(b)
                                                  if a[k].get(metric) is not None and b[k].get(metric) is not None}, config)
            rows.append(dict(model=m, regime=regime, task=task, common=len(common), statistic=metric,
                             value=data["macro"].get(metric), delta_vs_qwen=differences))
    return rows


def stage_contrasts(all_predictions, config):
    results = []
    comparisons = (("input_native", "input_processed"), ("input_processed", "stem"),
                   ("stem", "encoder_final"), ("encoder_final", "post_merge"),
                   ("post_merge", "llm_visual_input"), ("encoder_final", "llm_visual_input"))
    for model, predictions in all_predictions.items():
        eligible = [r for r in predictions if r["regime"] == "controlled" and r["family_holdout"] is None
                    and r["method"] in {"raw_linear_controlled", "nonlinear", "spatial_top"}
                    and ((r["target"] == "label" and r["mode"] == "single" and r["label"] != "witness"
                          and r["format"] in {"plein_champ","focus3_full"})
                         or (r["target"] == "tre_visible_mm" and r["mode"] == "paired" and r["format"] == "coupe16"))]
        for (task, method), rows in grouped(eligible, lambda r: (r["task"], r["method"])).items():
            index = {stage: {r["key"]: r for r in group} for stage, group in
                     grouped(rows, lambda r: r["stage"]).items()}
            kind = "binary" if task == "folds" else "regression"
            for first, last in comparisons:
                a, b = index.get(first, {}), index.get(last, {})
                common = sorted(set(a) & set(b))
                if not common:
                    continue
                p = summarize([a[k] for k in common], kind, config)["per_patient"]
                q = summarize([b[k] for k in common], kind, config)["per_patient"]
                metrics = ("auroc", "auprc") if kind == "binary" else ("ranking", "mae")
                for metric in metrics:
                    paired = {k: q[k][metric]-p[k][metric] for k in p.keys() & q.keys()
                              if p[k].get(metric) is not None and q[k].get(metric) is not None}
                    p_stats = bootstrap_patients({k: p[k][metric] for k in paired}, config)
                    q_stats = bootstrap_patients({k: q[k][metric] for k in paired}, config)
                    results.append(dict(model=model, task=task, method=method, statistic=metric,
                                        from_stage=first, to_stage=last, common=len(common),
                                        first=p_stats["mean"], last=q_stats["mean"],
                                        difference=bootstrap_patients(paired, config)))
    return results


def limits_of_detection(cells, config):
    out = []
    group = grouped(cells, lambda r: (r["format"], r["amplitude_mm"]))
    for (fmt, amp), levels in group.items():
        available = {r["diameter_mm"]: r for r in levels}
        pass_ = set()
        compatible = []
        equivalence_low, equivalence_high = config["chance_equivalence"]
        for size, r in available.items():
            stats = r.get("auroc")
            if stats and stats["low"] is not None and stats["low"] > .5 and stats["mean"] >= config["practical_auroc"]:
                pass_.add(size)
            if stats and stats["low"] is not None and equivalence_low <= stats["low"] <= stats["high"] <= equivalence_high:
                compatible.append(size)
        confirmed = []
        for size in pass_:
            larger = {s for s in config["factorial_diameters_mm"] if s > size}
            if larger and larger <= pass_:
                confirmed.append(size)
        out.append(dict(format=fmt, amplitude_mm=amp, minimum_mm=min(confirmed) if confirmed else None,
                        tested_passing_mm=sorted(pass_), tested_with_support_mm=sorted(
                            s for s, r in available.items() if r["status"]=="adequate"),
                        equivalence_interval_mm=sorted(compatible),
                        status="confirmed_within_protocol" if confirmed else "unconfirmed" if pass_ else "not_reached"))
    return out


def show(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def model_figures(pdf, model, bilan, predictions):
    name = MODEL_NAMES.get(model, model)
    values = [r for r in predictions if primary(r) and r["regime"]=="controlled" and r["task"]=="alignment"]
    if values:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for case, rows in grouped(values, lambda r: r["case"]).items():
            ax.scatter([r["actual"] for r in rows], [r["score"] for r in rows], s=11, label=f"Cas {case}")
        upper = max(max(r["actual"],r["score"]) for r in values)
        ax.plot([0,upper],[0,upper], lw=.8, color=".5")
        ax.set(xlabel="TRE visible (mm)", ylabel="TRE prédite hors patient (mm)", title=f"{name} · alignement")
        ax.legend(ncols=4, fontsize=8)
        show(pdf, fig)
    raw_alignment = [r for r in predictions if r["task"] == "alignment" and r["target"] == "tre_visible_mm"
                     and r["stage"] == "llm_visual_input" and r["regime"] == "controlled"
                     and r["format"] == "coupe16" and r["method"] in {"legacy_cosine","compact_scores_l2_mean"}]
    if raw_alignment:
        fig, axs = plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for ax, method, label in zip(axs,("legacy_cosine","compact_scores_l2_mean"),
                                     ("Distance cosinus","Distance L2"),strict=True):
            for case, values in grouped([r for r in raw_alignment if r["method"] == method],lambda r:r["case"]).items():
                ax.scatter([r["actual"] for r in values],[r["score"] for r in values],s=9,label=f"Cas {case}")
            ax.set(xlabel="TRE visible (mm)",ylabel=label)
        if axs[0].collections:
            axs[0].legend(ncols=2,fontsize=7)
        fig.suptitle(f"{name} · sensibilité brute des tokens visuels")
        show(pdf, fig)
    series = [r for r in bilan["statistics"] if r["target"]=="label" and r["scope"]=="hard_negative_primary"
              and r["regime"]=="controlled" and r["mode"]=="single"
              and r["family_holdout"] is None and r["method"] in ("raw_linear_controlled","nonlinear","spatial_top")]
    order = ("input_native","input_processed","stem","depth_25","depth_50","depth_75","encoder_final",
             "internal_merge","post_merge","llm_visual_input")
    if series:
        fig, ax = plt.subplots(figsize=(10, 4),layout="constrained")
        for method, conditions in grouped(series,lambda r:r["method"]).items():
            coords = []
            for r in conditions:
                stats = r["macro"].get("auroc",{})
                if r["stage"] in order and stats.get("mean") is not None:
                    coords.append((order.index(r["stage"]), stats))
            coords.sort(key=lambda t: t[0])
            if coords:
                x = [k for k,_ in coords]
                y = [s["mean"] for _,s in coords]
                ax.plot(x,y,"o-",label=method)
                for i,s in coords:
                    if s["low"] is not None:
                        ax.vlines(i,s["low"],s["high"], alpha=.45)
                    ax.text(i,s["mean"]+.018,str(s["patients"]),fontsize=7)
        ax.set_xticks(range(len(order)),order,rotation=35,ha="right")
        ax.axhline(.5, lw=.7, color=".5")
        ax.set(ylabel="AUROC macro-patient", title=f"{name} · pli contre compression valide · nombres de patients")
        if ax.lines:
            ax.legend(fontsize=8)
        show(pdf, fig)

    cells = primary_cells(bilan)
    if cells:
        field = [c for c in cells if c["format"]=="plein_champ"]
        if field:
            amplitudes = sorted({c["amplitude_mm"] for c in field})
            sizes = sorted({c["diameter_mm"] for c in field})
            fig, axes = plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
            for ax, metric in zip(axes,("auroc","auprc","sensitivity"),strict=True):
                mat = np.full((len(amplitudes),len(sizes)),np.nan)
                for c in field:
                    stats = c.get(metric)
                    if stats and stats["mean"] is not None:
                        mat[amplitudes.index(c["amplitude_mm"]),sizes.index(c["diameter_mm"])]=stats["mean"]
                image = ax.imshow(mat,origin="lower",vmin=0,vmax=1,cmap="viridis")
                ax.set_xticks(range(len(sizes)),sizes)
                ax.set_yticks(range(len(amplitudes)),amplitudes)
                ax.set(xlabel="Diamètre nominal (mm)",ylabel="Amplitude (mm)",title=metric)
            fig.colorbar(image,ax=axes,shrink=.7)
            fig.suptitle(f"{name} · mêmes cellules positives/compressions valides · blanc si effectif insuffisant")
            show(pdf, fig)

    vals = [p for p in predictions if p["regime"]=="controlled" and p["task"]=="folds" and primary(p)
            and p["format"]=="plein_champ" and p["label"]!="witness"]
    curves = []
    for patient, rows in grouped(vals,lambda r:r["case"]).items():
        y = [r["actual"] for r in rows]
        if len(set(y))!=2:
            continue
        q = [r["score"] for r in rows]
        curves.append((patient,roc_curve(y,q)[:2],precision_recall_curve(y,q)[:2]))
    if curves:
        fig, axs = plt.subplots(1,2,figsize=(9,4),layout="constrained")
        for patient, (fpr,tpr), (precision,recall) in curves:
            axs[0].plot(fpr,tpr,label=f"Cas {patient}")
            axs[1].plot(recall,precision)
        axs[0].set(xlabel="FPR",ylabel="Sensibilité",title="ROC descriptive par patient")
        axs[1].set(xlabel="Rappel",ylabel="Précision",title="Précision-rappel par patient")
        axs[0].legend(fontsize=7)
        fig.suptitle(f"{name} · plis contre compressions valides")
        show(pdf, fig)

    groups = {r["label"]: [] for r in predictions if primary(r) and r["regime"] == "controlled"
              and r["task"] == "folds"}
    for r in predictions:
        if primary(r) and r["regime"] == "controlled" and r["task"] == "folds":
            groups[r["label"]].append(r["score"])
    if groups:
        labels = {"positive":"Pli visible","hard_negative":"Déformation sans pli","witness":"Témoin"}
        fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
        ax.boxplot(list(groups.values()),tick_labels=[f"{labels[k]}\nn = {len(a)}" for k,a in groups.items()])
        ax.set(ylabel="Score du probe hors patient",title=f"{name} · distribution par type d’exemple")
        show(pdf, fig)

    response = [p for p in predictions if p["stage"]=="llm_visual_input" and p["task"]=="folds"
                and p["target"]=="label" and p["method"] in ("compact_focus_scores_cosine_mean","compact_focus_scores_l2_mean")
                and p["format"] in ("focus3_full","focus3_128mm")]
    if response:
        fig, axs = plt.subplots(1,2,figsize=(9,4),layout="constrained")
        for ax, method in zip(axs,("compact_focus_scores_cosine_mean","compact_focus_scores_l2_mean")):
            for fmt, points in grouped([p for p in response if p["method"]==method], lambda r:r["format"]).items():
                ax.scatter([p["metrics"]["fold_mm3"] for p in points],[p["score"] for p in points],s=9,alpha=.45,label=fmt)
            ax.set(xlabel="Volume à J < 0 (mm³)",ylabel="Distance au témoin",title=method.split("_")[-2])
            ax.legend(fontsize=8)
        fig.suptitle(f"{name} · compressions pTVreg · région du foyer fournie")
        show(pdf, fig)


def primary_cells(bilan):
    return [c for c in bilan["detectability"] if primary(c,include_ablation=True) and c["regime"]=="controlled"]


def overlay_page(pdf, model, folder, dataset, examples, predictions):
    rows = [r for r in predictions if r["stage"]=="llm_visual_input"
            and r["method"]=="spatial_top" and r["mode"]=="single" and r["regime"]=="controlled"]
    examples = {r["key"]: r for r in examples}
    path = folder / "experiments" / digest(["llm_visual_input", "folds", "controlled"])[:20] / "spatial-single.npz"
    if not rows or not path.is_file():
        return
    suitable = [r for r in rows if len(examples[r["key"]]["frames"])==1]
    positive = [r for r in suitable if r["dice"] is not None]
    neg = [r for r in suitable if r.get("false_areas")]
    selected = []
    if positive:
        selected.extend([("Recouvrement le plus haut", max(positive,key=lambda r:(r["dice"],r["key"]))),
                         ("Recouvrement le plus bas", min(positive,key=lambda r:(r["dice"],r["key"])))])
    if neg:
        selected.append(("Plus de foyers signalés sur un contrôle",max(neg,key=lambda r:(r["false_areas"],r["key"]))))
    if not selected:
        return
    with np.load(path,allow_pickle=False) as archive:
        fig, axes = plt.subplots(len(selected),2,figsize=(8,3.1*len(selected)),layout="constrained",squeeze=False)
        for (label, score), (left,right) in zip(selected,axes):
            example = examples[score["key"]]
            frame = example["frames"][0]
            image = read_panel(dataset,frame["candidate"])
            with np.load(dataset/example["target"],allow_pickle=False) as truth:
                mask = truth["0_fold"]
            left.imshow(image)
            if mask.any():
                left.contour(mask,levels=[.5],colors="red",linewidths=1)
            right.imshow(image)
            right.imshow(archive[score["key"]][0],extent=(-.5,511.5,511.5,-.5),alpha=.5,vmin=0,vmax=1,cmap="magma",
                         interpolation="nearest")
            left.set_title(f"Cas {example['case']} · {label}",fontsize=9)
            right.set_title("Carte de la tête spatiale")
            left.axis("off")
            right.axis("off")
        fig.suptitle(f"{MODEL_NAMES[model]} · coupe annotée et carte hors patient")
        show(pdf, fig)


def compare_pixel_heads(pixels, predictions, config):
    results = []
    if pixels is None or not (pixels/"bilan.json").exists():
        return results
    baselines = read_json(pixels/"bilan.json")
    for task in baselines["tasks"]:
        baseline = list(read_predictions(pixels/task/"predictions.jsonl.gz"))
        for model, rows in predictions.items():
            available = {r["key"]: r for r in rows if primary(r) and r["task"] == task
                         and r["regime"] == "controlled"}
            kind = "binary" if task == "folds" else "regression"
            metric = "auroc" if task == "folds" else "ranking"
            for name, points in grouped(baseline, lambda r:r["method"]).items():
                common = [r for r in points if r["key"] in available
                          and (task != "folds" or r["label"] != "witness")]
                if not common:
                    continue
                p = summarize(common, kind, config)
                q = summarize([available[r["key"]] for r in common], kind, config)
                delta = {k: v[metric]-p["per_patient"][k][metric] for k,v in q["per_patient"].items()
                         if v.get(metric) is not None and p["per_patient"][k].get(metric) is not None}
                results.append(dict(model=model, baseline=name, task=task, statistic=metric, common=len(common),
                                    pixel_value=p["macro"].get(metric), encoder_value=q["macro"].get(metric),
                                    encoder_minus_pixels=bootstrap_patients(delta,config)))
    return results


def coverage(examples):
    rows = []
    for r in examples:
        metrics = r.get("metrics") or {}
        rows.append(dict(key=r["key"], patient=r["case"], task=r["task"], regime=r["regime"],
                         family=r["family"], orientation=r["orientation"], format=r["format"], label=r["label"],
                         label_3d=r.get("label_3d"), visible_landmarks=r.get("n_visible"),
                         tre_visible_mm=r.get("tre_visible_mm"), tre_global_mm=r.get("tre_global_mm"),
                         diameter_mm=r.get("nominal_diameter_mm"), amplitude_mm=r.get("nominal_amplitude_mm"),
                         resolution_before_upsampling=r.get("resolution_px"), original_example=r.get("base_key"),
                         panels=len(r["frames"]), landmark_inverse_p95_mm=r.get("inverse_p95_mm"),
                         **{k: metrics.get(k) for k in ("j_min", "j_p05", "fold_mm3", "fold_mm2", "fold_fraction",
                             "fold_fraction_domain", "j_negative_integral", "rms_displacement_mm",
                             "max_displacement_mm", "diameter_native_pixels", "diameter_panel_pixels")},
                         native_gradient_mean=mean_present([f["native_scores"].get("texture") for f in r["frames"]])))
    return rows


def resolution_table(predictions, config):
    results = []
    for model, p in predictions.items():
        good = [r for r in p if r["regime"] == "controlled" and primary(r,include_ablation=True)
                and (r["task"] == "alignment" or r["label"] != "witness")]
        originals = {r["key"]: r for r in good if r.get("resolution_px") is None}
        derived = [r for r in good if r.get("base_key") in originals]
        for (task,side), sample in grouped(derived,lambda r:(r["task"],r["resolution_px"])).items():
            kind = "binary" if task == "folds" else "regression"
            metric = "auroc" if task == "folds" else "mae"
            a = summarize([originals[r["base_key"]] for r in sample],kind,config)
            b = summarize(sample,kind,config)
            delta = {case: b["per_patient"][case][metric]-v[metric] for case,v in a["per_patient"].items()
                     if v.get(metric) is not None and b["per_patient"][case].get(metric) is not None}
            results.append(dict(model=model,task=task,previous_pixels=side,stage="llm_visual_input",statistic=metric,
                                common=len(sample),original=a["macro"].get(metric),ablation=b["macro"].get(metric),
                                ablation_minus_original=bootstrap_patients(delta,config)))
    return results


def resources_table(root, models):
    rows = []
    for model in models:
        features = root/"features"/model
        path = features/"extraction.json"
        if not path.is_file():
            continue
        device = read_json(path)["device"]
        proofs = root/"smoke"/device
        proof = read_json(proofs/f"{model}.json") if (proofs/f"{model}.json").is_file() else {}
        views = proof.get("square_views", [])
        profiles = [read_json(p) for p in sorted((features/"profiles").glob("*.json"))]
        complete = next((p for p in reversed(profiles) if not p["pilot_only"] and p["complete"]),{})
        profile_path = proofs/f"{model}-profile.json"
        profile = read_json(profile_path) if profile_path.is_file() else {}
        costs = [v for p in profiles if not p["pilot_only"] for v in p["panel_cost"]]
        rows.append(dict(model=model,device=device,panels=complete.get("requested"),
                         peak_device_mib=max((p["peak_device_mib"] for p in profiles
                                              if p["peak_device_mib"] is not None),default=None),
                         cache_gib=complete.get("bytes",0)/2**30 if complete else None,
                         estimate_seconds=profile.get("end_to_end_seconds"),
                         profile_mode=profile.get("run_mode"), cached_timings=profile.get("cached_timings"),
                         seconds_per_new_panel=mean_present([r["wall_seconds"] for r in costs]),
                         square_processed_size=[v["processed_size"] for v in views],
                         square_token_grids=[v["merged_grid"] for v in views],
                         square_stages=[k for k,v in proof.get("square_stages",{}).items() if v],
                         square_unmapped=[k for k,v in proof.get("square_stages",{}).items()
                                          if v and all(r["grid"] is None for r in v)]))
    return rows


def report(output, dataset, examples, models, score_dirs, config, vlm_root, pixels=None):
    output.mkdir(parents=True,exist_ok=True)
    folders = {m:p for m,p in models.items() if (p/"bilan.json").is_file()}
    if not folders:
        raise ValueError("Aucune évaluation exploitable pour le rapport")
    snapshot = frozen_judgments(dataset, examples, vlm_root, folders, output/"jugements-figes.json")
    by_model, predictions, limits = {}, {}, []
    for m, folder in folders.items():
        b = read_json(folder/"bilan.json")
        by_model[m] = b
        predictions[m] = [r for branch in b["branches"]
                          for r in read_predictions(folder/"experiments"/branch/"predictions.jsonl.gz")]
        limits.extend(dict(model=m, **r) for r in limits_of_detection(primary_cells(b),config))
    compared = intercomparison(predictions,config)
    vlm = compare_vlms(snapshot,examples,predictions,config,output.parent/"features")
    raw_match, match = matching_table({m:score_dirs[m] for m in folders},examples)
    contrasts = stage_contrasts(predictions,config)
    baselines = compare_pixel_heads(pixels,predictions,config)
    resolution = resolution_table(predictions,config)
    resources = resources_table(output.parent,folders)
    for name, rows in (("comparatif-apparie",compared),("seuils-et-couverture",limits),
                       ("comparatif-juges",vlm),("matching",match),("matching-par-repere",raw_match),
                       ("contrastes-etapes",contrasts),("comparatif-pixels-apparie",baselines),
                       ("couverture",coverage(examples)),("ablation-resolution",resolution),
                       ("ressources",resources)):
        csv_table(output/f"{name}.csv",rows)
    with PdfPages(output/"figures.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.axis("off")
        lines = [f"{len(examples)} exemples préparés · {len({r['case'] for r in examples})} cas DIR-Lab"]
        lines.extend(f"{MODEL_NAMES[m]} · {b['scored']} / {b['planned']} exemples scorés"
                     for m, b in by_model.items())
        ax.set_title("Benchmark mécaniste des représentations visuelles",loc="left",pad=16)
        ax.text(0, .94, "\n\n".join(lines), va="top", fontsize=11, transform=ax.transAxes)
        show(pdf, fig)
        for m,b in by_model.items():
            model_figures(pdf,m,b,predictions[m])
            overlay_page(pdf,m,folders[m],dataset,examples,predictions[m])
    text = ["# Benchmark mécaniste des représentations visuelles", "",
            f"{len(examples)} exemples préparés sur {len({r['case'] for r in examples})} cas.",
            "Les prédictions des probes sont hors patient. Les cas 1 et 2 servent au développement.",
            "Les intervalles rééchantillonnent les patients en conservant leurs observations et leurs prédictions.",
            "",
            "| Modèle | Exemples scorés | TRE visible et classement apparié | Plis et AUROC appariée |",
            "|---|---:|---:|---:|"]
    for m,b in by_model.items():
        aligned = next((r.get("value") for r in compared if r.get("model")==m and r["regime"]=="controlled"
                        and r["task"]=="alignment"),None)
        folded = next((r.get("value") for r in compared if r.get("model")==m and r["regime"]=="controlled"
                        and r["task"]=="folds"),None)
        def number(x):
            return f"{x['mean']:.3f}" if x and x["mean"] is not None else "indisponible"
        text.append(f"| {MODEL_NAMES[m]} | {b['scored']}/{b['planned']} | {number(aligned)} | {number(folded)} |")
    text.extend(["", "## Lecture des résultats", "",
                 "Les nuages de points donnent la TRE prédite en fonction de la TRE visible, en millimètres.",
                 "Les comparaisons entre étapes tiennent compte de leur géométrie et du périmètre commun.",
                 "Les cibles binaires opposent les plis visibles aux témoins et aux compressions valides. La couverture comptabilise aussi les ambiguïtés et les plis hors coupe.",
                 "Les compressions sans pli, les échecs entre familles et les scores avec témoin renseignent la spécificité.",
                 "Un seuil exploratoire repose sur les cellules avec effectif suffisant, un IC au-dessus du hasard et une confirmation aux tailles supérieures.",
                 "L’effectif de ce protocole rend les FPR à 1 % et 5 % trop imprécis.",
                 "",
                 "[Figures](figures.pdf) · [Comparatif apparié](comparatif-apparie.csv) · [Comparaisons entre étapes](contrastes-etapes.csv) · [Bilan](bilan.json)"])
    (output/"README.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    write_json(output/"bilan.json",dict(models=list(folders), examples=len(examples), comparaisons=compared,
                                       limites=limits, juges=vlm, matching=match, comparatif_pixels=baselines,
                                       resolution=resolution))
    return dict(models=list(folders),examples=len(examples))
