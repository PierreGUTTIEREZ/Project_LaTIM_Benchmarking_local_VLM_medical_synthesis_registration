"""Rapport étudiant du pilote à partir des agrégats, sans images/réponses médicales."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1])
summary = json.loads((folder / "student_summary.json").read_text())
diagnostic = json.loads((folder / "check_diagnostic.json").read_text())
models = summary["models"]
names = {
    "medgemma:latest": "MedGemma 4,3B",
    "medgemma:27b": "MedGemma 27B",
    "gemma4:latest": "Gemma4 8B",
    "qwen3.8:27b": "Qwen3.8 27B",
    "tencent/WeVisOne-VL-4B": "Tencent WeVisOne 4B",
}
ollama = list(names)[:4]


def paired_difference(model, condition, layout, a, b):
    scores = models[model]["scores"]
    aa = {r["patient"]: r["score"] for r in scores[f"{condition}/{layout}/{a}"]}
    bb = {r["patient"]: r["score"] for r in scores[f"{condition}/{layout}/{b}"]}
    return [aa[p] - bb[p] for p in sorted(aa.keys() & bb.keys())]


fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for ax, condition, a, b, title in [
    (
        axes[0],
        "alignment",
        "bspline",
        "rigid_control",
        "Alignement : note B-spline moins note translation de 8 mm",
    ),
    (
        axes[1],
        "plausibility",
        "identity",
        "fold",
        "Plausibilité : note anatomie initiale moins note plis artificiels",
    ),
]:
    for offset, layout, color, label in [
        (-0.18, "axial", "#2878B5", "3 coupes axiales"),
        (0.18, "multiplanar", "#E89A37", "6 vues"),
    ]:
        values = [paired_difference(m, condition, layout, a, b) for m in ollama]
        means = [np.mean(v) if v else np.nan for v in values]
        positions = np.arange(len(ollama)) + offset
        ax.bar(positions, means, width=0.34, color=color, label=label, alpha=0.8)
        for x, vv in zip(positions, values):
            ax.scatter([x] * len(vv), vv, color="black", s=18, zorder=3)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set(title=title, ylabel="Écart de note (points /100)", ylim=(-15, 25))
    ax.grid(axis="y", alpha=0.2)
axes[0].legend(loc="upper left")
axes[1].set_xticks(range(len(ollama)), [names[m] for m in ollama])
fig.text(
    0.5,
    0.01,
    "Barres : moyenne appariée ; points : patients. Deux patients seulement ; une paire MedGemma manque.",
    ha="center",
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(folder / "controles_pilote.png", dpi=160)
plt.close(fig)

seconds = diagnostic["timing"][0]["gpu_session_seconds"]
table = []
for model, label in names.items():
    r = models[model]
    valid = r["status"].get("ok", 0)
    table.append(
        f"| {label} | {valid}/32 | {r['median_latency_s']:.2f} s | {r['peak_board_vram_mib'] / 1024:.2f} Gio |"
    )

text = f"""# Pilote VLM — résultats expliqués

**Le pilote est terminé : 160 réponses sauvegardées, analyse terminée, code de sortie 0.**
Le calcul GPU a duré **{seconds / 60:.2f} minutes**, chargements et échauffements compris.
Les réponses brutes sont conservées sur le serveur. Aucun benchmark final ni entraînement aval n'a été lancé.

## Ce qui a été testé

Deux patients de développement (1 et 2), quatre variantes (identité, translation de 8 mm,
B-spline, plis artificiels), deux présentations et cinq modèles. Une seule réponse par
entrée : ce pilote ne mesure pas encore la stabilité des répétitions.

Deux questions différentes :
- **Plausibilité** : le CT déformé seul garde-t-il une anatomie crédible ?
- **Alignement** : le CT déformé correspond-il à la cible, montrée par une fusion rouge/cyan ?

Un score élevé signifie une appréciation favorable, **pas une probabilité de justesse**.
Les patients 3–10 n'ont pas servi à ces choix de présentation ou de prompt.

## 1. Le logiciel fonctionne-t-il ?

| Modèle | Réponses JSON valides | Temps médian d'une requête | VRAM maximale observée |
|---|---:|---:|---:|
{chr(10).join(table)}

Le temps médian exclut l'échauffement. La mémoire est le total de la carte échantillonné
pendant les requêtes, affichage compris ; ce n'est pas une allocation exacte du modèle
ni une garantie du pic de chargement. Tencent tourne en BF16/Transformers ; les autres
en Q4_K_M/Ollama : le moteur et la quantification diffèrent.

**127 réponses valides sur 160.** MedGemma compact a une réponse JSON tronquée par la
limite de 384 tokens. Tencent a 32 sorties textuelles hors contrat JSON. Ses 32 textes
contiennent un motif de note, mais aucun objet JSON valide : ce diagnostic évoque un
problème de suivi du format, sans démontrer une incapacité de jugement. Aucun nombre
n'a été extrait pour remplacer les scores manquants. L'adaptateur doit être testé sur
le développement avant de considérer Tencent comme un juge exploitable.

## 2. Une note valide est-elle une bonne évaluation ?

**Pas automatiquement.** Quelques observations concrètes :

- Gemma4 donne **95/100 à toutes les comparaisons d'alignement**, y compris les contrôles
  dégradés. Il ne les distingue pas dans ce pilote.
- MedGemma 27B donne **90/100 à toutes les comparaisons d'alignement à six vues**.
  Sa réponse bien formatée ne suffit donc pas à établir sa capacité à classer les champs.
- Qwen3.8 varie davantage : pour le patient 1 à six vues, il attribue **98 au B-spline,
  92 à l'identité, 78 à la translation et 72 aux plis**. Il préfère le B-spline aux
  contrôles dégradés. Son classement n'épouse cependant pas exactement la TRE : les
  plis ont une TRE de 7,94 mm contre 9,02 mm pour la translation, mais une note plus basse.
  Deux patients ne prouvent pas une supériorité générale.
- La plausibilité est moins simple : Qwen distingue les plis dans les trois coupes
  axiales, mais son score reste très élevé (92 ou 95). À six vues, la séparation est plus faible.

![Réaction des juges aux contrôles](controles_pilote.png)

**Comment lire cette figure :** une barre positive indique que le modèle préfère le
contrôle attendu comme meilleur ; zéro signifie la même note ; une valeur négative
indique une préférence inversée. Les points noirs sont les patients, pas de nouveaux
patients indépendants. Une paire MedGemma manque à cause du JSON invalide.

Ces écarts sont des contrôles de sensibilité. Ils ne constituent pas une précision
clinique. Les plis sont artificiels et les images 2D ne montrent pas tout le volume.

## 3. Décision après contrôle

Le pilote est **terminé techniquement**, mais il ne justifie pas de lancer aveuglément
la configuration finale. La règle de gel initiale ne regarde que la validité du JSON :
elle favoriserait six vues à cause d'une seule réponse tronquée, alors que les contrôles
montrent que davantage de vues n'améliore pas systématiquement les jugements.

Avant le test final, il est pertinent de faire un petit second pilote, toujours sur les
patients 1–2 : limiter la longueur des justifications, corriger/tester le format Tencent
et choisir la présentation séparément de sa seule validité syntaxique. Les résultats
actuels doivent rester conservés comme premier essai, y compris les échecs.

## 4. Durée : correction de l'estimation initiale

L'estimation initiale de 4–8 heures était trop élevée pour ces modèles et ces entrées.
Le temps réellement mesuré est **3 min 15 s pour le pilote GPU**. Une extrapolation des
temps de requête donne environ **24 minutes** pour 432 requêtes par modèle Ollama
({sum(models[m]["median_latency_s"] for m in ollama) * 432 / 60:.1f} minutes avec les médianes observées),
avant marges, chargements et analyse. **30–60 minutes** serait donc un budget plus
réaliste pour les quatre juges, à paramètres inchangés ; les corrections et l'apprentissage
aval sont distincts. Cette extrapolation n'est pas une durée garantie.

## Fichiers pour aller plus loin

- [Synthèse structurée](student_summary.json) : comptages, temps et scores des seuls patients pilotes.
- [Diagnostic et mesures](check_diagnostic.json) : contrôles statistiques et temps de session.
- [Tableau des jugements](judgments.csv) : scores, variantes et métriques de référence.
- [Statistiques détaillées](benchmark_summary.json) : bootstrap par patient ; avec deux patients,
  même un intervalle numérique très étroit ne donne pas de preuve de généralisation.

Les justifications VLM ne sont pas des avis cliniques ni une preuve de leur raisonnement interne.
"""
(folder / "RAPPORT_PILOTE.md").write_text(text, encoding="utf-8")
print(f"Rapport écrit dans {folder / 'RAPPORT_PILOTE.md'}")
