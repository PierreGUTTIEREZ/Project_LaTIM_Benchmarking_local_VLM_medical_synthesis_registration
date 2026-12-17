# Benchmark mécaniste des encodeurs visuels sur DIR-Lab

Version adaptée au projet 32 et au corpus vérifié sur la station le 4 décembre 2026. Le benchmark cherche à savoir si l’erreur de recalage ou un pli du champ laisse un signal mesurable dans les pixels, s’il est décodable dans les représentations visuelles et à quelle étape sa décodabilité change. L’alignement est la tâche prioritaire. La plausibilité topologique fait l’objet d’une mesure distincte.

## Données et formats effectivement évalués

Les dix acquisitions thoraciques DIR-Lab sont utilisées. Pour l’alignement, **T00 est le fixe** et **T50 recalé par pTVreg est le candidat**. Cinq réglages existent par patient. Les vues axiales et coronales couvrent des plans distincts d’un même patient.

| Tâche | Régime | Entrée de la passe visuelle | Exemples avant ablation |
|---|---|---|---:|
| Alignement | Rejeu des panneaux VLM | Un PNG de trois fusions rouge/cyan. Rejeu du format commun en fenêtre grise historique. | 100 |
| Alignement | Contrôlé | Le fixe et le recalé sont encodés séparément à la même position. Deux positions dans chaque plan sont sélectionnées dans la série de 16 selon la disponibilité des repères fixes. Une observation correspond à une paire sur une seule coupe. | 200 |
| Plausibilité | Rejeu des panneaux VLM | Un PNG en niveaux de gris qui assemble trois coupes de la variante issue de la banque de compressions. Le témoin est encodé séparément pour les distances appariées. | 432 |
| Plausibilité | Contrôlé, banque de compressions | Une coupe proche du centre du foyer, en plein champ ou avec un champ de 128 mm, et son témoin apparié. | 320 |
| Plausibilité | Contrôlé, plan factoriel | Une coupe du CT déformé et son témoin. Plein champ, plus trois cadrages sur deux cellules du plan. | 2 080 |

Le corpus comporte **3 132 exemples de base** et **682 variantes de résolution**, soit **3 814 exemples et 2 707 PNG distincts** après déduplication. Les variantes de résolution réduisent l’information spatiale à 256 ou 128 pixels avant de revenir au panneau de 512 pixels. Le champ de vue et la géométrie des repères restent identiques. Les probes sont entraînés avec les panneaux d’origine pour cette comparaison.

Le rejeu reprend les PNG archivés et utilise le graphe instrumenté de llama.cpp. Les poids et le projecteur sont rapprochés de l’inventaire du benchmark comportemental. Le contrôle de parité porte sur l’extracteur visuel précédent. La correspondance avec les réponses Ollama porte sur les entrées et les poids vérifiés. Les comparaisons 16 ou 32 fichiers, RGB multifenêtrage, permutations de canaux et A/B appartiennent à la campagne de jugement VLM. Le benchmark mécaniste reprend ici le format archivé commun à trois coupes et les paires 2D contrôlées décrites dans le tableau.

## Cibles et portée des conclusions

### Alignement

La **TRE locale en mm** est calculée sur les repères dont les positions fixe et recalée se trouvent dans le même plan à un demi-voxel près. Le champ pTVreg est un champ pull de T00 vers T50. Son inversion locale sert à projeter les repères homologues sur la coupe recalée. Une TRE locale est retenue à partir de deux repères. La TRE moyenne du volume sert d’analyse secondaire.

Sur les huit patients évalués, 145 paires contrôlées et 46 mosaïques archivées disposent d’une TRE locale avant ablation. Présenter en premier la TRE prédite en fonction de la TRE visible, en mm, avec la diagonale, les points par patient, l’erreur absolue et le classement des variantes d’une même paire. Le matching rapporte l’erreur en mm et sa couverture, avec une référence sans déplacement et une référence liée à la granularité de la grille de tokens.

### Plausibilité

Le pli désigne une inversion locale du **champ de recalage**. La cible visuelle opérationnelle est l’intersection du masque où `J < 0` avec les coupes envoyées. Le terme « pli visible » dans les données désigne cette intersection géométrique. La perception du pli par un humain ou un VLM reste l’objet de l’expérience.

La banque historique applique des **compressions provoquées sur une base pTVreg**. Le second générateur applique un déplacement compact à l’acquisition, avec des diamètres de 2, 4, 8, 16 et 32 mm et des amplitudes de 0,5, 1, 2 et 4 mm. Compression, expansion et cisaillement sont des noms de générateurs. Le Jacobien calculé définit le label. Dans le plan factoriel, un positif repose sur l’accord entre le déterminant analytique et les différences finies, avec une bande de tolérance de 0,02. Les cas ambigus et les plis hors coupe restent dans les effectifs de couverture.

L’expérience centrale oppose **pli sur la coupe et déformation valide difficile**. Le plan mesure cette séparation dans des cellules appariées par patient, site, taille nominale et amplitude. Les témoins sans déformation servent de contrôle distinct. Sur les huit patients évalués, le régime contrôlé de base contient 305 positifs, 824 négatifs difficiles et 480 témoins. Parmi les mosaïques archivées de ces patients, les cibles binaires comportent **47 positifs et 32 témoins**. La spécificité calculée sur ces mosaïques concerne donc les témoins. La spécificité face aux déformations valides est estimée dans le régime contrôlé.

La gravité est exprimée en **mm³ à Jacobien négatif**, avec le minimum de J, l’intégrale négative et les déplacements en complément. La fraction historique est rapportée au masque pulmonaire. Pour le générateur factoriel, la fraction est rapportée au support pulmonaire local. Toute figure en pourcentage doit indiquer son dénominateur. L’observation de plis spontanés dans les sorties pTVreg relève d’un volet de validation distinct, comme l’audit morphologique déjà réalisé.

## Analyses et décisions statistiques

- **Observabilité dans les pixels.** Calculer les distances et mesures structurelles sur les pixels natifs, fenêtrés et préparés par l’encodeur. Les contrôles supervisés HOG et CNN utilisent une réduction explicite à 64 × 64. Les crops centrés sur le foyer mesurent le potentiel quand sa localisation est fournie. Le crop fixe et le plein champ renseignent la situation de recherche du défaut.
- **Décodabilité dans les représentations.** Comparer distances globales et locales, probes linéaires, MLP et tête spatiale sur les mêmes patients. Les étapes sont définies à partir du graphe de chaque modèle. MiniCPM sépare vue d’ensemble et tuiles. Les blocs précoces de Muse alimentent les probes globaux parce que leur ordre spatial suit les fenêtres du graphe.
- **Détection des plis.** Présenter les heatmaps taille × amplitude, AUROC et AUPRC, sensibilité, fausses alertes et cartes de localisation. Laisser vides les cellules sans support apparié suffisant. Les seuils de taille portent sur les cellules observées et la confirmation aux tailles supérieures. Avec dix patients, les faibles FPR à 1 % ou 5 % restent indéterminés.
- **Comparaison avec les réponses archivées.** Apparier par identifiant de requête, version du modèle et mode. Pour l’alignement, comparer le classement à TRE visible. Pour les plis, afficher les effectifs de décisions communes, les verdicts incertains, la sensibilité et les fausses alertes. Les requêtes écartées en qualification, tronquées, invalides ou absentes figurent dans la couverture. Dans cet instantané, Nemotron n’a des jugements comparables qu’en mode désactivé. Chez Muse, la couverture comparable est partielle et limitée à `low`.
- **Validation.** Les cas 1 et 2 ont servi au développement. Chacun des cas 3 à 10 est évalué à son tour avec un probe entraîné sur d’autres patients. Les réglages se font dans des groupes d’entraînement internes. Toutes les variantes d’un même patient restent liées. Les intervalles rééchantillonnent les patients en conservant leurs observations et leurs prédictions. Les résultats distinguent l’effet en moyenne des écarts entre patients et l’incertitude.

Une différence de performance à la sortie du merger ou au niveau des tokens LLM renseigne la décodabilité pour les probes testés. Un probe supervisé peut exploiter un signal présent dans des tokens alors que les réponses VLM restent peu sensibles. L’attribution d’une cause demanderait une intervention contrôlée sur le pipeline de jugement. Un intervalle large laisse la question ouverte.

## Exécution et vérifications

Les six encodeurs sont Qwen3.8 27B, Gemma 4 31B, MiniCPM‑V 4.7, Nemotron Nano Omni, Tencent WeMM‑Ecom et Muse Glimmer. Les six ont passé la parité CPU. Le parcours Qwen a été vérifié sur 36 exemples jusqu’au PDF. La relance a réutilisé les 40 panneaux de cet essai. La préparation et les ressources CUDA de la campagne complète sont deux vérifications distinctes. Le débit, le pic VRAM et le volume du cache sont mesurés pendant le pilote sur RTX 5090. Les latences du benchmark textuel et du premier pipeline cosinus correspondent à un autre calcul.

Le périmètre de lancement, les commandes, les artefacts et la reprise sont dans le [guide d’exécution](EXECUTION_BENCHMARK_MECANISTE.md). Les audit et manifeste du corpus ainsi que les jugements figés sont conservés dans le dossier serveur `~/projets/groupe32/runs/embeddings-mecanistes-20261204`.
