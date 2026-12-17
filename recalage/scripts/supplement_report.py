"""Rapport CPU du complément : séparer contrôles analytiques, interphases et apprentissage."""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import auc, clustered_interval, correlation, csv_file
from common import config, read_json, write_json
from scripts.final_report import NAMES, interval, number


def calibration(rows):
    """Ne jamais mélanger les contrôles T00/T00 avec les recalages T00/T50."""
    rows = [r for r in rows if r["variant"].startswith("self_") and r["score"] is not None]
    good_bad = [r for r in rows if r["tre_mean_mm"] <= 2 or r["tre_mean_mm"] >= 5]
    pairs = []
    for patient in sorted({r["patient"] for r in rows}):
        values = {r["variant"]: r["score"] for r in rows if r["patient"] == patient}
        if "self_0mm" in values and "self_16mm" in values:
            pairs.append({"patient": patient, "delta": values["self_0mm"] - values["self_16mm"]})
    n = config()["bootstrap_patients"]
    return {
        "n_inputs": len(rows),
        "rho": clustered_interval(
            rows,
            lambda rr: correlation([r["score"] for r in rr], [-r["tre_mean_mm"] for r in rr]),
            n,
        ),
        "auc": clustered_interval(
            good_bad,
            lambda rr: auc([r["score"] for r in rr], [r["tre_mean_mm"] <= 2 for r in rr]),
            n,
        ),
        "perfect_minus_16mm": clustered_interval(
            pairs, lambda rr: float(np.mean([r["delta"] for r in rr])) if rr else None, n
        ),
    }


def build(base):
    out, run, bank = base / "analysis", base / "benchmark", base / "bank"
    out.mkdir(parents=True, exist_ok=True)
    spec = read_json(run / "run.json") if (run / "run.json").exists() else {}
    models = spec.get("selected_models", config()["models"])
    raw = [read_json(p) for p in (run / "responses").glob("*.json")]
    groups = defaultdict(list)
    for response in raw:
        groups[response["model"], response["input"]["id"]].append(response)
    rows = []
    for (model, _), repeats in groups.items():
        item = repeats[0]["input"]
        scores = [r["judgment"]["score"] for r in repeats if r["status"] == "ok"]
        metrics = read_json(bank / f"case{item['patient']:02}" / item["variant"] / "result.json")[
            "metrics"
        ]
        rows.append(
            {
                "model": model,
                "patient": item["patient"],
                "split": item["split"],
                "variant": item["variant"],
                "condition": item["condition"],
                "score": statistics.mean(scores) if scores else None,
                "n_valid": len(scores),
                "n_recorded": len(repeats),
                "repeat_std": statistics.pstdev(scores) if len(scores) >= 2 else None,
                "tre_mean_mm": metrics["tre_mean_mm"],
            }
        )
    csv_file(out / "supplement_judgments.csv", rows)
    statistics_by_model, control_table, cost_table = {}, [], []
    for model in models:
        rr = [r for r in raw if r["model"] == model]
        valid = [r for r in rr if r["status"] == "ok"]
        latencies = [r["latency_client_seconds"] for r in rr]
        peaks = [r["vram_board_peak_mib"] for r in rr if r.get("vram_board_peak_mib") is not None]
        cost_table.append(
            f"| {NAMES[model]} | {len(valid)}/288 | {number(statistics.median(latencies) if latencies else None)} | {number(max(peaks) / 1024 if peaks else None)} |"
        )
        statistics_by_model[model] = {}
        for split in ["train", "validation", "test"]:
            selected = [
                r
                for r in rows
                if r["model"] == model and r["split"] == split and r["condition"] == "alignment"
            ]
            statistics_by_model[model][split] = calibration(selected)
        test = statistics_by_model[model]["test"]
        selected = [
            r
            for r in rows
            if r["model"] == model and r["split"] == "test" and r["condition"] == "alignment"
        ]
        means = []
        for shift in [0, 1, 3, 8, 16]:
            values = [
                r["score"]
                for r in selected
                if r["variant"] == f"self_{shift}mm" and r["score"] is not None
            ]
            means.append(number(statistics.mean(values) if values else None, 1))
        control_table.append(
            f"| {NAMES[model]} | {' | '.join(means)} | {interval(test['rho'])} | {interval(test['auc'])} |"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model in models:
        for ax, condition in zip(axes, ["alignment", "plausibility"]):
            selected = [
                r
                for r in rows
                if r["model"] == model
                and r["split"] == "test"
                and r["condition"] == condition
                and r["score"] is not None
            ]
            x, y = [], []
            for shift in [0, 1, 3, 8, 16]:
                values = [r["score"] for r in selected if r["variant"] == f"self_{shift}mm"]
                if values:
                    x.append(shift)
                    y.append(statistics.mean(values))
            ax.plot(x, y, ".-", label=NAMES[model])
            ax.set(
                title=condition,
                xlabel="Translation connue (mm)",
                ylabel="Score moyen",
                ylim=(-2, 102),
            )
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "controles_positifs.png", dpi=150)
    plt.close(fig)

    references, reference_table = [], []
    for path in sorted(bank.glob("case*/reference/result.json")):
        record = read_json(path)
        old = read_json(path.parents[1] / "bspline/result.json")["metrics"]
        m = record["metrics"]
        references.append(
            {
                "patient": record["patient"],
                "split": record["split"],
                "old_tre_mm": old["tre_mean_mm"],
                "reference_tre_mm": m["tre_mean_mm"],
                "fold_fraction": m["fold_fraction"],
                "inverse_mean_mm": m["inverse_mean_mm"],
            }
        )
        reference_table.append(
            f"| {record['patient']} | {record['split']} | {number(old['tre_mean_mm'])} | {number(m['tre_mean_mm'])} | {number(100 * m['fold_fraction'], 3)} | {number(m['inverse_mean_mm'])} |"
        )
    csv_file(out / "reference_comparison.csv", references)
    tests = [r for r in references if r["split"] == "test"]
    good = sum(r["reference_tre_mm"] <= 2 for r in tests)
    original_path = base.parent / "analysis-final-20261106/judgments.csv"
    old_rows = list(csv.DictReader(original_path.open())) if original_path.exists() else []
    reference_scores = []
    for model in models:
        before = {
            int(r["patient"]): float(r["score"])
            for r in old_rows
            if r["model"] == model
            and r["variant"] == "bspline"
            and r["condition"] == "alignment"
            and r["split"] == "test"
            and r["score"]
        }
        after = {
            r["patient"]: r["score"]
            for r in rows
            if r["model"] == model
            and r["variant"] == "reference"
            and r["condition"] == "alignment"
            and r["split"] == "test"
            and r["score"] is not None
        }
        common = sorted(before.keys() & after.keys())
        a = statistics.mean(before[p] for p in common) if common else None
        b = statistics.mean(after[p] for p in common) if common else None
        reference_scores.append(
            f"| {NAMES[model]} | {len(common)}/3 | {number(a, 1)} | {number(b, 1)} | {number(b - a if common else None, 1)} |"
        )

    training = [read_json(p) for p in (base / "learning").glob("*/test.json")]
    learning_table, selections = [], []
    for method in ["vlm", "random", "oracle"]:
        records = [r for r in training if r["selection"] == method]
        values = [p["tre_mean_mm"] for r in records for p in r["patients"]]
        by_patient = [
            number(
                statistics.mean(
                    [
                        p["tre_mean_mm"]
                        for r in records
                        for p in r["patients"]
                        if p["patient"] == patient
                    ]
                )
            )
            if records
            else "—"
            for patient in config()["splits"]["test"]
        ]
        learning_table.append(
            f"| {method} | {len(records)}/3 | {' | '.join(by_patient)} | {number(statistics.mean(values) if values else None)} |"
        )
    for path in sorted((base / "selections").glob("*.json")):
        record = read_json(path)
        values = [
            read_json(bank / f"case{e['patient']:02}" / e["variant"] / "result.json")["metrics"][
                "tre_mean_mm"
            ]
            for e in record["examples"]
        ]
        selections.append(
            {
                "method": record["method"],
                "seed": record["seed"],
                "n_examples": len(values),
                "mean_selected_target_tre_mm": statistics.mean(values),
            }
        )
    csv_file(out / "selection_quality.csv", selections)
    comparison = (
        read_json(out / "learning_comparison.json")
        if (out / "learning_comparison.json").exists()
        else {}
    )
    expected = 1440
    valid = sum(r["status"] == "ok" for r in raw)
    summary = {
        "post_hoc_exploratory": True,
        "expected_responses": expected,
        "saved_responses": len(raw),
        "valid_responses": valid,
        "calibration": statistics_by_model,
        "reference_test_good_count": good,
        "reference_test_count": len(tests),
        "completed_trainings": len(training),
        "learning_comparison": comparison,
    }
    write_json(out / "supplement_summary.json", summary)
    text = f"""# Expériences complémentaires — rapport étudiant

**Complément exploratoire après examen du premier test.** L'évaluation initiale est conservée.
VLM : {len(raw)}/{expected} réponses sauvegardées, {valid} JSON valides.
Apprentissage : {len(training)}/9 entraînements terminés. Une étape manquante n'est pas un résultat nul.

## 1. Contrôle positif et translations connues

Le CT T00 est comparé à lui-même, puis échantillonné avec une translation x de 1, 3,
8 ou 16 mm. La TRE est connue par construction. Ces contrôles **ne sont pas des
recalages interphases réussis** et ne sont pas utilisés pour entraîner le réseau.
Prompts, modèles, trois coupes axiales et seuils 2/5 mm sont inchangés.
Les résultats suivants concernent les patients 8–10, avec moyenne de trois répétitions.

| Modèle | Score 0 mm | 1 mm | 3 mm | 8 mm | 16 mm | ρ score/−déplacement [IC95] | AUROC contrôles [IC95] |
|---|---:|---:|---:|---:|---:|---|---|
{chr(10).join(control_table)}

Pour l'alignement, la note devrait tendre à diminuer avec la translation. En plausibilité,
une translation rigide préserve l'anatomie mais peut modifier le champ visible. Les deux
questions restent distinctes. Les intervalles rééchantillonnent les patients (2 000 tirages).

![Contrôles positifs, test](controles_positifs.png)

## 2. Référence conventionnelle plus aboutie

Rigide → affine → B-spline composés, quatre résolutions, 256/256/768 itérations par
résolution, grille finale 8 mm, NCC avec régularisation de courbure pour la B-spline.
Les variantes avec/sans ROI HU sont comparées seulement sur les pilotes 1–2 ; le choix
est conservé dans `development/choice.json`. La ROI n'est pas une segmentation clinique.
Les repères ne participent pas à l'optimisation. L'inverse est optimisé séparément.

| Patient | Partition | B-spline initial : TRE mm | Référence : TRE mm | Plis % | Cohérence inverse mm |
|---|---|---:|---:|---:|---:|
{chr(10).join(reference_table)}

Sur le test, {good}/{len(tests)} références atteignent le seuil prédéfini ≤2 mm.
Les contrôles parfaits ne sont pas ajoutés à ce décompte. Aucun choix du protocole de
référence ne dépend de ces TRE de test ; leur lecture reste postérieure au premier test.

Les notes d'alignement suivantes comparent la B-spline initiale à la nouvelle référence,
sur les mêmes patients disponibles. Une amélioration de TRE sans hausse du score indique
une faible sensibilité dans cette comparaison ; les contrôles parfaits sont exclus.

| Modèle | Patients appariés | Score B-spline initial | Score référence | Référence−initial |
|---|---:|---:|---:|---:|
{chr(10).join(reference_scores)}

## 3. Filtrage VLM / aléatoire / oracle et apprentissage

Pool commun : quatre recalages conventionnels initiaux et la nouvelle référence,
patients train 3–6 seulement ; filtre numérique commun de plis ≤1 %. Chaque bras
retient deux champs par patient, soit huit exemples. Le juge MedGemma compact et le
budget sont ceux du protocole initial. Ses notes initiales sont réutilisées pour les
champs inchangés ; la référence reçoit de nouvelles notes avec le même prompt.
Les égalités VLM sont départagées aléatoirement avec une graine tracée, jamais avec la TRE.
Le même petit U-Net 3D réalise 400 étapes, pour les graines 32/33/34. Le patient 7 choisit
le checkpoint ; les patients 8–10 servent à l'évaluation. Les contrôles T00/T00 sont exclus.
PyTorch privilégie les opérations déterministes et avertit lorsque certaines opérations
CUDA peuvent varier entre exécutions, même à graine fixée.

| Sélection | Graines terminées | TRE patient 8 | Patient 9 | Patient 10 | Moyenne mm |
|---|---:|---:|---:|---:|---:|
{chr(10).join(learning_table)}

Différence appariée VLM−aléatoire : **{interval(comparison.get("vlm_minus_random_tre_mm", {}))} mm**.
Différence VLM−oracle : **{interval(comparison.get("vlm_minus_oracle_tre_mm", {}))} mm**.
Une différence négative favorise VLM. Les graines sont moyennées par patient avant
le bootstrap ; elles n'ajoutent pas de patients indépendants. L'oracle choisit les cibles
avec la TRE d'entraînement, mais ne garantit pas la meilleure généralisation du réseau.
[Qualité des cibles sélectionnées](selection_quality.csv), [mesures du réseau](learning.csv).

## 4. Format et coût du complément VLM

| Modèle | JSON valides / prévus | Latence médiane s | Pic carte échantillonné Gio |
|---|---:|---:|---:|
{chr(10).join(cost_table)}

Les médianes incluent les répétitions et les caches, après échauffement. Tencent utilise
Transformers BF16 et une grammaire JSON ; les autres Ollama Q4_K_M. Le pic de carte
inclut l'affichage et peut manquer un pic bref. Les checkpoints réseau conservent aussi
le temps et le pic de mémoire CUDA allouée par le processus, qui est une autre mesure.

## 5. Portée et fichiers

Ce complément ne transforme pas les patients déjà examinés en nouveau test aveugle.
Trois patients donnent des incertitudes fragiles. Les contrôles artificiels n'établissent
pas une qualité clinique ; les justifications ne sont pas des avis cliniques. Le petit
réseau et ses quatre patients d'entraînement sont une base pédagogique. Son inverse
est prédit en inversant les canaux, sans supervision inverse spécifique.

[Résumé structuré](supplement_summary.json), [jugements](supplement_judgments.csv),
[référence](reference_comparison.csv). Réponses brutes, images, champs et checkpoints
restent sous `{base}` sur le serveur. Les erreurs et le stade courant sont conservés
dans `pipeline-status.json` ; une interruption ne produit aucun score imputé.
"""
    (out / "RAPPORT_COMPLEMENTS.md").write_text(text, encoding="utf-8")
    print("Rapport complémentaire :", out / "RAPPORT_COMPLEMENTS.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    build(parser.parse_args().base)
