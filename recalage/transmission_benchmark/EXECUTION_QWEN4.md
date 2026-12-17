# Benchmark Qwen4‑35B‑A3B sur la RTX 5090

Qwen4 est installé en **Q6_K** avec le projecteur **BF16**. Le lanceur utilise l’installation dédiée de llama.cpp b12973. Les données, journaux de réponses et rapports détaillés restent sur la station.

## Lancement

La commande complète utilise le fichier de réservation du créneau convenu. Elle calcule d’abord les embeddings et produit le comparatif avec les six encodeurs déjà évalués. Elle lance ensuite les jugements et rapproche les deux volets sur leurs mosaïques communes.

```bash
cd /home/student/projets/groupe32/releases/qwen4-benchmark-6222f86e1bbe
bash scripts/qwen4_station.sh all --reservation "$RESERVATION_G32"
```

Les deux volets sont également accessibles individuellement. Les exemples ci-dessus et ci-dessous utilisent les dossiers de la release historique. Depuis un nouveau checkout, lancer le jugement avec `bash scripts/qwen4_station.sh run --output /chemin/de/campagne --reservation "$RESERVATION_G32"`. Pour une nouvelle extraction mécaniste, utiliser `bash scripts/qwen4_embeddings_station.sh run --output /chemin/de/campagne --reservation "$RESERVATION_G32"` puis `compare --candidate /chemin/de/campagne --reference /chemin/des/references`. Les comparaisons requièrent un corpus et une configuration d’évaluation compatibles.

```bash
bash scripts/qwen4_station.sh run --reservation "$RESERVATION_G32"
bash scripts/qwen4_embeddings_station.sh benchmark --reservation "$RESERVATION_G32"
```

Pour un essai du moteur de jugement sur les cas 1 et 2, `run --partition pilot --limit 24 --reservation "$RESERVATION_G32"` enregistre les premières requêtes du plan. Cette limite s’applique à l’invocation. Le lanceur répartit les premiers essais entre géométries d’entrée et modes de raisonnement. La commande complète reprend ces résultats dans le même dossier.

## Jugement des images

Les deux manifestes corrigés, séries et mosaïques, fournissent **4 584 entrées distinctes** sur les 10 cas DIR‑Lab. Les entrées communes sont encodées une fois par mode et réutilisées dans les deux rapports. Les deux partitions restent séparées.

| Tâche | Entrées | Requêtes avec les quatre modes |
|---|---:|---:|
| Plausibilité | 2 584 | 10 336 |
| Alignement | 1 900 | 7 600 |
| Comparaison A/B | 100 | 400 |
| **Total** | **4 584** | **18 336** |

Le plan traite les treize blocs existants. Il couvre axial et coronal, niveaux de gris et fenêtres RGB, fusions, côte à côte et fichiers séparés, séries de 3, 8, 16 et 32 fichiers, ordre et repères des coupes, placement, croppage, prompts et compressions fortes. Les messages, images, références et positions viennent des manifestes d’origine.

Les niveaux de raisonnement testés sont **`off`, `low`, `high` et `xhigh`**. Chaque requête dispose d’un seul slot de **49 152 jetons de contexte**. Le budget de sortie commence à 2 048, 4 096, 8 192 et 16 384 jetons respectivement. Une fin par longueur déclenche une nouvelle tentative avec un budget supérieur, jusqu’à 8 192 pour `off` et 32 768 avec raisonnement. Les images, le prompt, le mode et la graine restent identiques. Chaque tentative est enregistrée. Une sortie encore tronquée au plafond figure parmi les échecs et sa note reste vide.

La campagne écrit des recettes de reprise par requête dans `/home/student/projets/groupe32/runs/qwen4-ptvreg-20261204/records/`. La synthèse des statuts est dans `rapport/couverture.json`. Les rapports séparent `mosaic3` de `series16` et `pilot` de `exploratory`.

## Représentations visuelles

Le volet mécaniste reprend les **3 814 exemples et 2 707 panneaux uniques** de la campagne précédente. Il extrait les pixels traités et les activations du stem, des blocs intermédiaires, de la fin de l’encodeur, du merger et du projecteur. Une seule passe visuelle suffit par panneau. Les modes de raisonnement sont étudiés dans le volet de jugement.

Le lanceur vérifie l’extracteur sur le GPU puis mesure le temps par panneau et la VRAM sur un pilote. Après l’extraction, il libère le GPU et calcule les scores, les probes hors patient, les références pixel et le rapport sur CPU. Relancer la même commande avec le fichier du créneau suivant réutilise les activations déjà écrites et validées.

La comparaison avec Qwen3.8, Gemma, MiniCPM, Nemotron, Tencent et Muse utilise la sortie du projecteur et les exemples communs aux sept modèles. Elle vérifie l’identité du corpus et du protocole d’évaluation. Elle rapporte l’AUROC et l’AUPRC en plausibilité, ainsi que l’erreur absolue sur la TRE visible et le classement des recalages en alignement. La distance cosinus fournit un second classement en conditions contrôlées. Pour tester la confusion entre pli et déformation, un contrôle compare aussi les scores des plis et des compressions valides appariés par patient, site, taille, amplitude et orientation. Les écarts Qwen4 moins référence sont accompagnés d’intervalles obtenus par rééchantillonnage des patients. Le CSV indique l’effectif utilisé pour chaque écart.

Les sorties sont dans `/home/student/projets/groupe32/runs/embeddings-mecanistes-qwen4-20261204/`. Les figures se trouvent dans `rapport/figures.pdf`. Le dossier `comparatif-qwen4/` contient le tableau CSV et le bilan de couverture JSON. La commande `bash scripts/qwen4_embeddings_station.sh compare` régénère ces deux fichiers à partir des prédictions enregistrées. Le rapprochement final avec les verdicts de Qwen4 utilise les identifiants de requête et les empreintes des poids et du projecteur dans `rapport-avec-jugements/`.

## État vérifié avant le lancement

Sur CPU, les **32 contrôles de gabarit** passent, y compris les séries et les paires à 32 fichiers. Le test vision et JSON avec Qwen4 passe. Les activations finales de l’extracteur instrumenté concordent avec celles de l’extracteur de référence sur le test CPU. Les **36 exemples DIR‑Lab** de l’essai sur station couvrent l’extraction à toutes les étapes visuelles, les scores, les probes et le PDF. Le comparatif apparié a été vérifié sur l’essai avec Qwen3.8, et les six évaluations de référence du corpus complet ont la même empreinte. Les tests de reprise vérifient la remontée du plafond après troncature et la reprise au bon budget. Le premier passage sur la 5090 mesurera le débit, le pic VRAM et le comportement aux contextes les plus longs.

Les réglages du modèle et du raisonnement suivent la [fiche Qwen4 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). Le [protocole pTVreg](PROTOCOLE_BENCHMARK_FINAL.md) décrit les références et les conditions réutilisées.
