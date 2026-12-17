# Recalage pulmonaire DIR-Lab

Les scripts préparent les CT T00 et T50, évaluent les champs de recalage et mesurent la capacité des VLM à juger l’alignement et la plausibilité. Le [notebook de préparation des volumes](preparation_volumes_vlm.ipynb) illustre la préparation des images. Le [rapport du projet](../Registration/rapport-recalage.pdf) présente les résultats.

## Démarrer sur CPU

Sur Linux, depuis `recalage/`, avec Python 3.12 et `uv` installés :

```bash
uv sync --frozen --extra benchmark --extra learning
export CUDA_VISIBLE_DEVICES=
.venv/bin/python -m pytest -q
essai=$(mktemp -d)
OMP_NUM_THREADS=2 .venv/bin/python scripts/cpu_smoke.py "$essai"
```

Le fantôme synthétique produit un `result.json` avec la TRE en mm, le Jacobien et la cohérence inverse, ainsi que deux PNG synthétiques. La commande fonctionne sans données DIR-Lab, serveur Ollama ni poids. Le test optionnel du processeur Tencent nécessite un snapshot local et l’inventaire indiqué par `G32_MODELS_METADATA`. L’extra `learning` inclut les bibliothèques PyTorch de la station et sert aussi aux tests CPU du réseau.

## Choisir une chaîne

| Objectif | Entrée | Mode d’emploi |
| --- | --- | --- |
| Préparer les bruts DIR-Lab et calculer la banque itk-elastix | CT bruts et 300 repères T00/T50 par patient | [Socle itk-elastix](REPRISE.md#socle-itk-elastix) |
| Mesurer des champs pTVreg existants ou produire une nouvelle variante | NIfTI, champs et repères | [Outils pTVreg](REPRISE.md#outils-ptvreg) |
| Comparer les juges VLM sur les rendus pTVreg | Banque auditée, manifeste, modèles et moteurs locaux | [Benchmark pTVreg](transmission_benchmark/EXECUTION_BENCHMARK_FINAL.md) |
| Évaluer les représentations visuelles | Banque préparée, masques et modèles locaux | [Embeddings visuels](transmission_benchmark/EXECUTION_EMBEDDINGS_VISUELS.md) · [Benchmark mécaniste](transmission_benchmark/EXECUTION_BENCHMARK_MECANISTE.md) |
| Rejouer la campagne Qwen4 | Manifestes pTVreg, runtime et poids Qwen4 | [Procédure Qwen4](transmission_benchmark/EXECUTION_QWEN4.md) |
| Inspecter un champ et ses plis | Cas et champs déjà préparés sur la station | [Explorateur](explorateur_plis/README.md) |

Le [guide de reprise](REPRISE.md) décrit les entrées, les sorties et les versions utilisées sur la station. Le [protocole itk-elastix](PROTOCOLE.md), le [protocole volumique](PROTOCOLE_VLM_VOLUMIQUE.md) et le [protocole pTVreg](transmission_benchmark/PROTOCOLE_BENCHMARK_FINAL.md) précisent les conventions de calcul et les comparaisons.

Les volumes, repères, champs, rendus patients, poids et réponses individuelles restent dans l’environnement de calcul autorisé. Conserver le code, la configuration, le manifeste effectif et leurs empreintes avec chaque exécution.
