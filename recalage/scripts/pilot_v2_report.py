"""Comparaison étudiant des deux pilotes, à partir des seuls agrégats autorisés."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
old = json.loads((root / "pilot-20261106/student_summary.json").read_text())
folder = root / "pilot-20261106-v2"
new = json.loads((folder / "student_summary.json").read_text())
metrics = json.loads((folder / "benchmark_summary.json").read_text())
names = {
    "medgemma:latest": "MedGemma 4,3B",
    "medgemma:27b": "MedGemma 27B",
    "gemma4:latest": "Gemma4 8B",
    "qwen3.8:27b": "Qwen3.8 27B",
    "tencent/WeVisOne-VL-4B": "Tencent 4B",
}


def differences(model, condition, layout, a, b):
    scores = new["models"][model]["scores"]
    aa = {r["patient"]: r["score"] for r in scores[f"{condition}/{layout}/{a}"]}
    bb = {r["patient"]: r["score"] for r in scores[f"{condition}/{layout}/{b}"]}
    return [aa[p] - bb[p] for p in sorted(aa.keys() & bb.keys())]


fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for ax, condition, a, b, title in [
    (
        axes[0],
        "alignment",
        "bspline",
        "rigid_control",
        "Alignement : B-spline moins translation de 8 mm",
    ),
    (
        axes[1],
        "plausibility",
        "identity",
        "fold",
        "Plausibilité : anatomie initiale moins plis artificiels",
    ),
]:
    for offset, layout, color, label in [
        (-0.18, "axial", "#2878B5", "3 coupes axiales"),
        (0.18, "multiplanar", "#E89A37", "6 vues"),
    ]:
        vv = [differences(m, condition, layout, a, b) for m in names]
        x = np.arange(len(names)) + offset
        ax.bar(
            x,
            [np.mean(v) if v else np.nan for v in vv],
            width=0.34,
            color=color,
            alpha=0.8,
            label=label,
        )
        for position, values in zip(x, vv):
            ax.scatter(
                position + np.linspace(-0.025, 0.025, len(values)),
                values,
                color="black",
                s=18,
                zorder=3,
            )
    ax.axhline(0, color="black", linewidth=1)
    ax.set(title=title, ylabel="Écart de note (points /100)", ylim=(-15, 25))
    ax.grid(axis="y", alpha=0.2)
axes[0].legend(loc="upper left")
axes[1].set_xticks(range(len(names)), list(names.values()))
fig.text(
    0.5,
    0.015,
    "Barres : moyenne appariée ; points : les deux patients pilotes. Une seule réponse par entrée.",
    ha="center",
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(folder / "controles_v2.png", dpi=160)
plt.close(fig)

technical, contrasts = [], []
for model, label in names.items():
    a, b = old["models"][model], new["models"][model]
    technical.append(
        f"| {label} | {a['status'].get('ok', 0)}/32 | {b['status'].get('ok', 0)}/32 | "
        f"{b['median_latency_s']:.2f} s | {b['peak_board_vram_mib'] / 1024:.2f} Gio |"
    )
    da = np.mean(differences(model, "alignment", "axial", "bspline", "rigid_control"))
    dp = np.mean(differences(model, "plausibility", "axial", "identity", "fold"))
    contrasts.append(f"| {label} | {da:+.1f} points | {dp:+.1f} points |")
duration = sum(r["gpu_session_seconds"] for r in new["timing"])
estimate = 432 * sum(r["median_latency_s"] for r in new["models"].values()) / 60
text = f"""# Pilote v2 : format corrigé, jugement à évaluer séparément

**Terminé : {new["responses"]}/160 réponses sauvegardées et valides, analyse terminée,
code de sortie 0.** La session GPU a duré **{int(duration) // 60} min {round(duration) % 60:02d} s**.
Aucune campagne finale ni expérience d'apprentissage aval n'a été lancée pendant ce contrôle.

## Ce qui a changé

Les mêmes images des patients pilotes 1–2 ont été présentées. La justification est
limitée à 240 caractères et Tencent génère maintenant sous grammaire JSON, à l'instar
du contrat structuré demandé à Ollama. Le modèle choisit les valeurs ; aucune note
n'a été extraite ni reconstruite depuis les textes invalides du premier essai.
Le premier pilote reste conservé. Les patients 3–10 n'ont pas servi à cette correction.

## 1. Le problème technique est corrigé

| Modèle | JSON valides v1 | JSON valides v2 | Temps médian v2 | VRAM observée v2 |
|---|---:|---:|---:|---:|
{chr(10).join(technical)}

Tencent passe de **0/32 à 32/32**. MedGemma compact passe de **31/32 à 32/32**.
Le temps médian porte sur les requêtes mesurées après échauffement ; la VRAM est le
total de la carte échantillonné pendant les requêtes, affichage compris. Les moteurs
et quantifications diffèrent (Ollama Q4_K_M, Tencent Transformers BF16).

## 2. Le modèle distingue-t-il les défauts ?

Deux questions restent séparées : **alignement** = concordance avec le CT cible ;
**plausibilité** = aspect anatomique du CT seul. Un JSON valide ne démontre aucune des deux.

Le tableau suivant donne des écarts appariés, moyennés sur les deux patients, pour
les trois coupes axiales. Une valeur positive va dans le sens attendu du contrôle.

| Modèle | Alignement : B-spline − translation | Plausibilité : identité − plis |
|---|---:|---:|
{chr(10).join(contrasts)}

![Comparaison des contrôles et des rendus](controles_v2.png)

**Lecture :** une barre à zéro signifie que les deux conditions reçoivent la même note ;
une barre négative correspond à une préférence inversée. Les points sont les patients.
Ces écarts ne sont pas des pourcentages de réussite ni des probabilités cliniques.

- **Tencent et Qwen réagissent aux défauts d'alignement de ce pilote.** Par exemple,
  Tencent donne 96 au B-spline et 85 à la translation sur chacun des deux patients.
- **Tencent ne pénalise pas les plis sur les trois coupes de plausibilité** : il donne
  96 à l'anatomie initiale et 96 aux plis. Son format fonctionne ; sa fiabilité pour
  la plausibilité n'est donc pas établie.
- **Gemma4 reste constant à 95 sur l'alignement** ; MedGemma 27B reste constant à 90
  sur l'alignement axial et ne sépare pas les contrôles de plausibilité du tableau.
  Ces résultats faibles doivent rester dans la comparaison, sans les masquer.
- **MedGemma compact dépend du rendu** : ses contrôles axiaux sont plus cohérents ;
  avec six vues, il favorise parfois la mauvaise condition. Davantage de vues n'est
  pas automatiquement une amélioration.

## 3. Choix proposé pour la campagne finale

Le socle technique permet maintenant de comparer les **cinq modèles**, en conservant
les juges faibles comme comparateurs. Les **trois coupes axiales** constituent un choix
simple et raisonnable sur ce développement : elles donnent des contrôles plus cohérents
pour plusieurs modèles, à budget visuel plus faible. Les six vues pourront rester une
analyse secondaire. Ce choix doit être documenté et figé avant toute évaluation finale,
plutôt que décidé par le seul taux de JSON valides (ici 100 % partout).

Le pilote ne suffit pas à déclarer un vainqueur : seulement deux patients, contrôles
en partie artificiels, et **une seule réponse par entrée**. La stabilité attend la
campagne à trois répétitions ; la plausibilité n'a pas de vérité clinique certifiée.

## 4. Temps à prévoir

Avec les médianes observées, 432 requêtes par modèle × cinq modèles représentent
environ **{estimate:.1f} minutes de requêtes**. Un budget de **30–60 minutes** pour le
benchmark VLM complet, marges et analyse comprises, est plus réaliste que l'estimation
initiale de plusieurs heures. Il reste indicatif, hors apprentissage aval et incidents.

## Sources locales du rapport

- [Agrégats v2](student_summary.json) : scores, statuts, latences, mémoire et temps de session.
- [Statistiques v2](benchmark_summary.json) et [tableau des jugements](judgments.csv).
- [Premier pilote](../pilot-20261106/RAPPORT_PILOTE.md), conservé pour comparaison.

Les images et justifications médicales brutes restent sur la station autorisée.
"""
(folder / "RAPPORT_PILOTE_V2.md").write_text(text, encoding="utf-8")
print(f"Rapport écrit : {folder / 'RAPPORT_PILOTE_V2.md'}")
