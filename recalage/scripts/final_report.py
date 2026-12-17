"""Rapport étudiant automatique : agrégats seulement, aucune justification médicale exportée."""

import argparse
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_json, write_json

NAMES = {
    "medgemma:latest": "MedGemma 4,3B",
    "medgemma:27b": "MedGemma 27B",
    "gemma4:latest": "Gemma4 8B",
    "qwen3.8:27b": "Qwen3.8 27B",
    "tencent/WeVisOne-VL-4B": "Tencent 4B",
}


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def interval(value):
    if value.get("estimate") is None:
        return "—"
    ci = value.get("ci95")
    return number(value["estimate"]) + (f" [{number(ci[0])} ; {number(ci[1])}]" if ci else "")


def build_report(run, bank, analysis):
    spec = read_json(run / "run.json")
    cfg, models = spec["config"], spec["selected_models"]
    raw = [read_json(p) for p in (run / "responses").glob("*.json")]
    expected = len(spec["inputs"]) * cfg["repeats"] * len(models)
    state = read_json(run / "status.json") if (run / "status.json").exists() else {}
    complete = state.get("status") == "complete" and len(raw) == expected
    path = analysis / "judgments.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    for row in rows:
        row["patient"] = int(row["patient"])
        for key in ["score", "tre_mean_mm", "repeat_std"]:
            row[key] = float(row[key]) if row.get(key) else None
    test = [r for r in rows if r["split"] == "test" and r["score"] is not None]
    metrics = (
        read_json(analysis / "benchmark_summary.json")
        if (analysis / "benchmark_summary.json").exists()
        else {}
    )
    layout = spec["frozen"]["layout"]
    render_name = "trois coupes axiales" if layout == "axial" else "six vues dans les axes natifs"
    costs, alignment, plausibility, stability, diagnostics = [], [], [], [], {}
    for model in models:
        name = NAMES.get(model, model)
        rr = [r for r in raw if r["model"] == model]
        ok = [r for r in rr if r["status"] == "ok"]
        times = [r["latency_client_seconds"] for r in rr]
        memory = [r["vram_board_peak_mib"] for r in rr if r.get("vram_board_peak_mib") is not None]
        median = statistics.median(times) if times else None
        peak = max(memory) / 1024 if memory else None
        costs.append(
            f"| {name} | {len(ok)}/{len(spec['inputs']) * cfg['repeats']} | {number(median)} s | {number(peak)} Gio |"
        )
        diagnostics[model] = {
            "responses": len(rr),
            "valid": len(ok),
            "statuses": dict(Counter(r["status"] for r in rr)),
            "median_latency_seconds": median,
            "peak_board_vram_gib": peak,
        }
        a = metrics.get(f"{model}/alignment/{layout}/test", {})
        p = metrics.get(f"{model}/plausibility/{layout}/test", {})
        selected = [r for r in test if r["model"] == model and r["condition"] == "alignment"]
        good = sum(r["tre_mean_mm"] <= cfg["alignment_good_mm"] for r in selected)
        bad = sum(r["tre_mean_mm"] >= cfg["alignment_bad_mm"] for r in selected)
        alignment.append(
            f"| {name} | {len(selected)} | {interval(a.get('spearman_score_negative_tre', {}))} | "
            f"{interval(a.get('spearman_conventional_only', {}))} | {interval(a.get('auc_good_vs_bad_alignment', {}))} | {good}/{bad} |"
        )
        plausibility.append(
            f"| {name} | {interval(p.get('auc_intact_vs_artificial_fold_control', {}))} | "
            f"{interval(p.get('rigid_minus_identity_score', {}))} |"
        )
        repeats = defaultdict(list)
        for r in ok:
            if r["input"]["split"] == "test":
                repeats[r["input"]["id"]].append(r["judgment"]["score"])
        full = [v for v in repeats.values() if len(v) == cfg["repeats"]]
        same = sum(len(set(v)) == 1 for v in full)
        max_span = max((max(v) - min(v) for v in full), default=None)
        stability.append(f"| {name} | {same}/{len(full)} | {number(max_span, 0)} |")
        diagnostics[model]["test_unique_scores"] = len({r["score"] for r in selected})
        diagnostics[model]["test_good_bad_alignment"] = [good, bad]

    # Deux figures sur les seuls patients de test : score/TRE et contrôles appariés.
    columns = min(3, max(1, len(models)))
    fig, axes = plt.subplots(
        math.ceil(len(models) / columns),
        columns,
        squeeze=False,
        figsize=(4 * columns, 3.4 * math.ceil(len(models) / columns)),
    )
    for ax, model in zip(axes.flat, models):
        for patient in cfg["splits"]["test"]:
            rr = [
                r
                for r in test
                if r["model"] == model and r["condition"] == "alignment" and r["patient"] == patient
            ]
            ax.scatter(
                [r["tre_mean_mm"] for r in rr],
                [r["score"] for r in rr],
                label=f"Patient {patient}",
                s=24,
            )
        ax.set(
            title=NAMES.get(model, model),
            xlabel="TRE (mm, plus bas = mieux)",
            ylabel="Score d'alignement",
            ylim=(-2, 102),
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(models) :]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(analysis / "alignement_test.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, condition, first, second, title in [
        (
            axes[0],
            "alignment",
            "bspline",
            "rigid_control",
            "Alignement : B-spline moins translation 8 mm",
        ),
        (
            axes[1],
            "plausibility",
            "identity",
            "fold",
            "Plausibilité : identité moins plis artificiels",
        ),
    ]:
        for i, model in enumerate(models):
            rr = [r for r in test if r["model"] == model and r["condition"] == condition]
            aa = {r["patient"]: r["score"] for r in rr if r["variant"] == first}
            bb = {r["patient"]: r["score"] for r in rr if r["variant"] == second}
            delta = [aa[p] - bb[p] for p in sorted(aa.keys() & bb.keys())]
            if delta:
                ax.bar(i, np.mean(delta), color="#2878B5", width=0.6, alpha=0.75)
                ax.scatter(i + np.linspace(-0.07, 0.07, len(delta)), delta, color="black", zorder=3)
        ax.axhline(0, color="black", linewidth=1)
        ax.set(title=title, ylabel="Écart de score (points)")
        ax.grid(axis="y", alpha=0.2)
    axes[1].set_xticks(range(len(models)), [NAMES.get(m, m) for m in models], fontsize=9)
    fig.tight_layout()
    fig.savefig(analysis / "controles_test.png", dpi=150)
    plt.close(fig)

    flags = []
    for model, d in diagnostics.items():
        name = NAMES.get(model, model)
        if d["test_unique_scores"] == 1:
            flags.append(
                f"- **{name} donne une note d'alignement constante sur le test** : ces scores ne classent pas les variantes."
            )
        if not all(d["test_good_bad_alignment"]):
            flags.append(
                f"- **{name} : AUROC d'alignement non définie** : au moins une des classes prédéfinies est absente parmi les sorties valides. Ne pas déplacer les seuils après examen du test."
            )
        if d["valid"] != len(spec["inputs"]) * cfg["repeats"]:
            flags.append(
                f"- **{name} : réponses manquantes ou invalides**. Les analyses portent sur les réponses valides et peuvent subir un biais de couverture."
            )
    high = [
        r
        for r in test
        if r["condition"] == "alignment" and r["score"] >= 90 and r["tre_mean_mm"] >= 5
    ]
    examples = [
        f"| {NAMES.get(r['model'], r['model'])} | {r['patient']} | {r['variant']} | {number(r['tre_mean_mm'])} | {number(r['score'], 1)} |"
        for r in sorted(high, key=lambda r: -r["tre_mean_mm"])[:10]
    ]
    if high:
        flags.append(
            f"- **{len(high)} entrées de test ont une note ≥90 malgré une TRE ≥5 mm**. Une note élevée ne garantit donc pas un bon alignement selon les repères."
        )
    if not flags:
        flags.append(
            "- Aucun des signaux automatiques prédéfinis ci-dessus n'est observé ; cela ne constitue pas une validation clinique."
        )
    diagnoses = {
        "complete": complete,
        "expected_responses": expected,
        "saved_responses": len(raw),
        "valid_responses": sum(r["status"] == "ok" for r in raw),
        "models": diagnostics,
        "test_high_score_high_tre_count": len(high),
        "protocol_layout": layout,
        "test_patients": cfg["splits"]["test"],
    }
    write_json(analysis / "student_summary.json", diagnoses)
    report = f"""# Benchmark final du recalage — rapport étudiant

**État : {"TERMINÉ" if complete else "PARTIEL — interprétation limitée"}.**
{len(raw)}/{expected} réponses sauvegardées ; {diagnoses["valid_responses"]} respectent le contrat JSON.
Les calculs ci-dessous sont issus des sorties enregistrées. Aucun score manquant n'est remplacé.

## 1. Ce qui a été figé avant le test

{len(models)} modèles, {render_name} par PNG, fenêtre HU [−1000,200], prompts séparés
pour plausibilité et alignement, justification ≤240 caractères. Température 0, graine
{cfg["seed"]}, contexte Ollama {cfg["ollama"]["num_ctx"]}, sortie maximale {cfg["ollama"]["num_predict"]} tokens.
Tencent utilise Transformers BF16 et une grammaire JSON ; les autres Ollama Q4_K_M.
Les poids, prompts et empreintes sont conservés dans le manifeste du run et le protocole figé.

Les patients pilotes 1–2 ont servi aux réglages. Les patients d'entraînement {cfg["splits"]["train"]}
et de validation {cfg["splits"]["validation"]} ont des sorties séparées. Les résultats principaux
ci-dessous portent **uniquement sur les patients de test {cfg["splits"]["test"]}**.
Chaque entrée est répétée {cfg["repeats"]} fois ; son score moyen est utilisé pour la performance.

## 2. Le format et le coût — ensemble de la campagne

| Modèle | JSON valides / prévus | Latence médiane | Pic VRAM observé |
|---|---:|---:|---:|
{chr(10).join(costs)}

La latence client inclut lecture/encodage et appel local, après échauffement ; les durées
serveur sont aussi conservées séparément. La VRAM est le total de la carte échantillonné
toutes les 250 ms pendant les requêtes, affichage compris ; le pic de chargement peut
être différent. Moteur et quantification diffèrent. Le serveur est partagé : le verrou
reste coopératif et n'assure pas l'absence de tout usage non participant.

## 3. Alignement — est-ce que le score suit les repères ?

La **TRE** mesure l'erreur sur 300 correspondances par patient, en millimètres : plus bas
est meilleur. **ρ** est la corrélation entre score et −TRE : +1 signifie un classement
concordant, 0 aucune relation monotone, −1 un classement opposé. Les intervalles entre
crochets rééchantillonnent les patients, pas les coupes ni les répétitions.

| Modèle | Entrées test valides | ρ score/−TRE [IC95] | ρ champs optimisés seuls | AUROC [IC95] | Bons/mauvais |
|---|---:|---|---|---|---:|
{chr(10).join(alignment)}

L'AUROC compare les champs de TRE ≤{cfg["alignment_good_mm"]} mm aux champs ≥{cfg["alignment_bad_mm"]} mm,
seuils de recherche choisis avant le test. Les intermédiaires sont exclus de cette seule
métrique. 0,5 correspond à un classement non discriminant, 1 à une séparation parfaite
**de ces exemples**. « — » signifie non calculable : notes constantes, classe absente,
couverture insuffisante… Les seuils ne sont pas modifiés pour rendre la métrique calculable.

![Score d'alignement et TRE sur le test](alignement_test.png)

La colonne « champs optimisés seuls » exclut les contrôles artificiels. Elle aide à
vérifier si une performance globale repose surtout sur des dégradations faciles à repérer.

## 4. Plausibilité — question différente de l'alignement

Le juge voit le CT déformé seul. La TRE n'est pas une vérité clinique de plausibilité.
L'AUROC ci-dessous sépare seulement les contrôles initiaux/rigides des plis artificiels.
L'écart rigide−identité teste une invariance attendue, avec effets possibles du champ de vue.

| Modèle | AUROC contrôles intacts/plis [IC95] | Écart rigide−identité [IC95] |
|---|---|---|
{chr(10).join(plausibility)}

![Contrôles appariés sur les patients de test](controles_test.png)

Une barre positive va dans le sens attendu du contrôle ; zéro signifie la même note ;
une barre négative indique une préférence inversée. Chaque point représente un patient,
après moyenne des répétitions. L'alignement doit aussi être apprécié avec les TRE du CSV.

## 5. Stabilité des répétitions sur le test

| Modèle | Entrées avec trois scores identiques / trois réponses valides | Amplitude maximale observée |
|---|---:|---:|
{chr(10).join(stability)}

Température et graine sont identiques. La répétition décrit la stabilité résiduelle de
ce protocole ; une note fausse peut être parfaitement stable. Les entrées incomplètes
ne sont pas comptées comme stables et les répétitions ne créent pas de nouveaux patients.

## 6. Réussites, échecs et désaccords à examiner

{chr(10).join(flags)}

Exemples prédéfinis de notes élevées malgré une TRE élevée, sans justification médicale exportée :

| Modèle | Patient | Variante | TRE (mm) | Score moyen |
|---|---:|---|---:|---:|
{chr(10).join(examples) if examples else "| Aucun exemple répondant à ces seuils | | | | |"}

Les désaccords entre juges sont dans [disagreements.csv](disagreements.csv) ;
[agreement.json](agreement.json) donne leur accord par tâche et partition. Ni un accord
entre modèles ni une justification convaincante ne démontrent la justesse clinique ou
un accès fidèle au raisonnement interne.

## 7. Limites et conclusion de portée

Le test comprend {len(cfg["splits"]["test"])} patients : les intervalles bootstrap restent fragiles,
même lorsqu'ils paraissent très étroits. La banque combine optimisations conventionnelles
et contrôles artificiels ; les coupes 2D couvrent peu le volume. Il n'existe ici aucune
annotation humaine certifiée de plausibilité. Les scores 0–100 ne sont pas des probabilités.
Les résultats décrivent cette banque, ces modèles et ce rendu ; ils ne valident pas un usage clinique.

Le filtrage et l'apprentissage aval ne sont **pas exécutés par cette campagne**. Un gain
de corrélation VLM ne démontre pas un gain d'apprentissage du réseau de recalage.

## Reproduire et approfondir

[Résumé structuré](student_summary.json), [tableau des jugements](judgments.csv),
[statistiques](benchmark_summary.json), [couverture](benchmark_coverage.json),
[métriques des recalages](registration.csv). Les entrées et réponses brutes sont dans
`{run}` sur le serveur ; les images et justifications médicales y restent.
Le protocole figé est référencé par `run.json`. Aucune correction des prompts ou des
seuils à partir de ces résultats de test n'est appliquée à cette évaluation finale.
"""
    (analysis / "RAPPORT_FINAL.md").write_text(report, encoding="utf-8")
    print(f"Rapport étudiant enregistré : {analysis / 'RAPPORT_FINAL.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "bank", "analysis"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    build_report(args.run, args.bank, args.analysis)
