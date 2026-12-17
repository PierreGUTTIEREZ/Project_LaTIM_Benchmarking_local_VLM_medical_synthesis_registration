# Protocole du benchmark final des VLM de recalage pulmonaire

Projet 32 · LaTIM / Vincent Jaouen · 26 novembre 2026

**Document de référence pour l’agent.** En cas de divergence avec les documents antérieurs, appliquer les choix de ce protocole pour la nouvelle campagne. Les rapports et manifestes d’origine documentent les expériences déjà faites. Lire [le contexte du projet](../README.md), [les consignes recalage](../AGENTS.md) et [le guide de la station](../REPRISE.md) avant l’exécution.

## 1. Périmètre et décisions

- **Banque principale** : cinquante recalages pTVreg aux cinq réglages décrits ci-dessous, sur dix patients DIR-Lab 4DCT. Les résultats itk-elastix et MedGemma 1.5 4B servent de repères historiques dans le rapport. Le comparatif à exécuter comprend les **six modèles et les seize configurations** de la section 5.
- **Deux tâches et deux références**. En **plausibilité**, le VLM juge le CT candidat seul. On évalue la capacité à repérer un défaut visible à l’aide de la carte du Jacobien et d’une vérification visuelle. En **alignement**, il juge la coïncidence du fixe et du candidat. La référence de comparaison est la **TRE en mm** sur les repères.
- **Toutes les conditions 2D sont testées en axial et en coronal**, séparément, avec tous les modes de thinking demandés. Une condition d’entrée correspond ainsi à **32 combinaisons orientation × modèle/mode** avant de compter les patients et les candidats. Les nombres réels dépendent des entrées et modes qualifiés. Le 3D natif NV-Reason-CT est documenté par [l’essai NVIDIA antérieur](../REPRISE.md#releases-et-campagnes-de-la-station).
- **Format commun** : une série de **16 coupes ordonnées**, tirées des volumes natifs. Le repli technique commun est une **mosaïque de trois coupes de l’orientation étudiée**. Choisir le format commun après qualification et avant lecture des notes. Documenter la couverture et le coût dans les formats plus exigeants.
- **Recettes de rendu** : gris historique, gris large Google, RGB Google et permutation R/B de cette dernière. **Le triplet équipe est retiré de la campagne.** Sa fenêtre large [−3500, 150] HU donne un rendu peu discriminant à l’œil dans nos exemples. Cette décision porte sur le choix des entrées, sans résultat VLM attribué à cette recette.

## 2. Banque pTVreg et plis artificiels

### Sources et audit acquis

Sur `latim5090`, la banque est dans `/home/student/registration/`.

| Élément | Chemin ou état vérifié |
| --- | --- |
| CT fixe et mobile natifs | `data/CaseN/T00.nii.gz` et `data/CaseN/T50.nii.gz`. T50 est recalé sur T00. |
| Candidat et champ direct | `results_variantes/serie_v2_masque_i<réglage>/CaseN/T50_registered.nii.gz` et `flow.nii.gz`. Dans le chemin, écrire par exemple `60_40_20`. Les 50 candidats et 50 champs correspondent à la grille de T00. |
| Réglages | **20/10/5**, **25/14/6**, **30/18/8**, **40/25/12**, **60/40/20**. Il s’agit des nombres d’itérations par niveau. |
| Repères et mesures existantes | `data/landmarks/CaseN/T00.txt` et `T50.txt`, et `results_variantes/metrics_variantes.csv`. L’audit confirme 300 paires de repères par patient et reproduit la TRE moyenne et les statistiques globales de Jacobien à quatre décimales. |
| Domaine pulmonaire | Les dix masques dans `archives_anciens_scripts/masques/` ont été recréés à l’identique avec `creer_masques.py`. Ce sont des masques produits automatiquement. Pour rester comparable à l’audit, compter à l’intérieur du masque et de la marge de cinq voxels retranchée sur chaque face du volume. |
| Audit des plis | **24/50** recalages ont des voxels avec `J < 0` dans ce domaine pulmonaire. Avec seize coupes axiales uniformément réparties, **21/24** intersectent au moins un foyer et **18/24** intersectent leur plus gros foyer. Ces nombres décrivent une intersection géométrique. L’apparence du défaut sur le CT doit être vérifiée séparément. |

[Tableau des 50 recalages](../REPRISE.md#releases-et-campagnes-de-la-station) · [Méthode et contrôles de l’audit](../REPRISE.md#releases-et-campagnes-de-la-station) · [Morphologie des foyers](../REPRISE.md#releases-et-campagnes-de-la-station) · [Résumé morphologique](../REPRISE.md#releases-et-campagnes-de-la-station)

Le CSV pTVreg d’origine donne le pourcentage de `J ≤ 0` dans le volume hors bordure. Pour la plausibilité pulmonaire, la mesure principale est **la fraction de `J < 0` dans le masque**, avec son numérateur et son dénominateur. Conserver aussi le nombre de voxels avec `J = 0`. Un cas avec des plis et une bonne TRE est particulièrement utile pour dissocier les deux tâches.

| Réglage pTVreg | TRE moyenne sur 10 | Patients avec au moins un foyer pulmonaire | Patients dont au moins un foyer traverse les 16 axiales |
| --- | ---: | ---: | ---: |
| 20/10/5 | 2,05 mm | 0 | 0 |
| 25/14/6 | 1,63 mm | 0 | 0 |
| 30/18/8 | 1,31 mm | 6 | 4 |
| 40/25/12 | 1,26 mm | 9 | 8 |
| 60/40/20 | 1,21 mm | 9 | 9 |

Les exemples illustrés des cas 8 et 9 sont dans `~/projets/groupe32/runs/morphologie-ptvreg-20261126/Compte_rendu_foyers_pTVreg.pdf` sur la station.

### Série de défauts réellement produits par pTVreg

1. Utiliser les **candidats tels qu’ils sont sortis de pTVreg**. Conserver les cinq réglages dans la banque. L’alignement exploite la diversité des TRE. La plausibilité inclut les candidats avec et sans plis et privilégie, pour l’analyse appariée, les comparaisons chez un même patient avec des TRE proches.
2. **Cas 8** : exemple d’alignement avec un écart de TRE clair (4,51 contre 1,57 mm). Le plus gros foyer du réglage 60/40/20 mesure environ **10 470 mm³**. **Cas 9** : 30/18/8 et 60/40/20 donnent des TRE proches (**1,136 contre 1,118 mm**), avec **0 contre 9** des seize axiales traversées par un foyer pulmonaire.
3. Pour chaque orientation et sélection de coupes, recalculer les **indices traversés** par tous les foyers et par le plus gros foyer. Les résultats d’intersection axiale existants constituent un contrôle de reproduction. Calculer l’équivalent coronal à partir des mêmes champs et masques.
4. Relire les CT exacts sans surimpression avant d’afficher la carte du Jacobien. Consigner si un signe est visible, sa localisation, la structure concernée et l’incertitude. Pour la restitution, montrer le CT seul puis la carte de localisation.

### Série de compressions locales graduées

1. **Témoin** : repartir du champ pTVreg **25/14/6** de chaque patient. L’audit a vérifié l’absence de `J < 0` dans les dix masques. Le champ pTVreg est en **voxels**, sur la grille de T00. Avant de lui ajouter une perturbation définie en **mm**, vérifier et convertir explicitement sa convention. Pour un indice `p` dans T00 et le champ `u(p)`, la convention vérifiée est `x_f = A_f(p)` et `x_m = A_m(p + u(p))`, avec les affines des deux CT. Le déplacement physique est `x_m − x_f`. Vérifier ce calcul sur des points et reproduire le rendu du témoin avant toute injection.
2. **Réutiliser la compression locale de Gradio**. Son déplacement est dirigé vers un centre et s’annule progressivement au bord d’un support ellipsoïdal. Pour chaque patient, tirer **deux centres** reproductibles dans la région pulmonaire, ainsi que les **trois rayons en mm** et l’axe de compression. Répartir les positions dans le poumon et les directions entre X, Y, Z. Les cas 1–2 servent à fixer les plages de rayons et les limites de déplacement. Contrôler que le support prévu reste dans la région retenue. Pour un même foyer, figer centre, rayons, axe et atténuation.
3. **Faire varier la force et mesurer le pli obtenu.** Préparer un témoin partagé, une compression qui reste sans `J < 0` et six niveaux positifs proches de **60, 120, 200, 300, 500 et 900 mm³** pour le volume du plus gros foyer. Les repères **120, 300 et 900 mm³** correspondent approximativement aux quartiles des foyers principaux pTVreg. Les six cibles sont à qualifier sur les pilotes, puis à figer. Tester une plage de forces, rechercher les valeurs proches des cibles et n’utiliser une recherche par interpolation que si la progression locale est vérifiée. Conserver la force testée, le déplacement maximal ajouté, le volume atteint et l’écart à la cible. Un niveau non atteignable dans les limites prévues reste signalé. Comparer les mêmes coupes sur toutes les versions.
4. **Recalculer le CT à partir du T50 original sur la grille native**. Utiliser la même opération de resampling pour le témoin et les perturbations. Recalculer la carte du Jacobien et la fraction pulmonaire sur une grille fixée pour toute la série, avec le même masque et la même définition du domaine que pour la comparaison pTVreg. Contrôler que les changements restent autour du foyer et que la variante sans déformation ajoutée reproduit le témoin.
5. **Conserver les mesures de gravité** : fraction de `J < 0`, volume du plus gros foyer en mm³, dimensions, allongement, localisation, intersection avec les coupes et lecture du défaut. Le plus gros foyer pTVreg mesuré s’étend sur **89 × 49 × 83 mm** mais remplit seulement **2,9 %** de sa boîte. Utiliser les mesures réelles pour calibrer les **foyers obtenus** sous compression. Les rayons du support du générateur décrivent sa zone d’action. Le motif périodique antérieur reste un **contrôle extrême rapporté séparément**.

Avec deux foyers et sept versions modifiées par foyer (compression sans pli + six niveaux positifs), le plafond est de **15 volumes distincts par patient**, témoin partagé compris. Le décompte final vient du manifeste des niveaux réellement atteints. [Explorateur et code de compression](../explorateur_plis/README.md)

### Extension aux compressions fortes

Les six premiers niveaux sont conservés. L’extension vise **2 000, 4 000 et 6 000 mm³** avec les mêmes centres, ellipsoïdes, axes, atténuation, CT témoins et coupes que la série initiale. Seule la force de compression augmente, jusqu’au plafond déjà fixé de **28 mm de déplacement ajouté** et à la limite de force de 5. Le volume cible doit être encadré par des volumes mesurés. Une cible non atteignable est tracée par foyer. Les taux de détection doivent indiquer le nombre de foyers qui contribuent à chaque niveau et le nombre effectivement traversé par les coupes. La relecture des pilotes vérifie si les structures du CT changent assez pour qu’un juge puisse repérer la compression.

## 3. Entrées exactes et encodages

### Géométrie des coupes

- Construire deux séries indépendantes par entrée, **axiale seule** et **coronale seule**. Une requête reçoit une orientation. Avec `N` positions disponibles dans l’orientation retenue, choisir les indices 0-based par `rint(linspace(0, N-1, 16))` et vérifier leur unicité. Les axiales ordonnées vont de la tête vers les pieds, avec l’avant en haut de chaque image. Les coronales ordonnées vont de l’avant vers l’arrière, avec la tête en haut de chaque image. La droite du patient apparaît à gauche dans les deux plans. Consigner l’axe, le sens DIR-Lab, les indices et les distances en mm depuis l’indice zéro. Utiliser les mêmes indices du fixe et de tous ses candidats. [Convention originale DIR-Lab](https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/_files/format-document.pdf)
- Garder la résolution native du CT comme source. Pour les cas 6 et 9 déjà vérifiés, l’axiale native est de **512 × 512** avec environ **0,97 mm/pixel**. En coronal, respecter le pas vertical natif, **2,5 mm** sur ces cas. Utiliser des panneaux de 512 × 512 avec conservation des proportions physiques et marge de remplissage si nécessaire. Conserver les dimensions source et les dimensions réellement encodées. Éviter l’étirement des coronales. Un panneau apparié a deux CT à résolution par panneau comparable.
- Dans le test de **densité**, utiliser **8, 16 et 32** positions ordonnées sur le même intervalle, avec positions distinctes et séries imbriquées si possible. Pour le test d’**ordre**, permuter les mêmes fichiers et conserver la permutation. Les indices d’origine restent dans le manifeste. Dans le test **SLICE**, conserver les mêmes images et le même ordre dans les deux bras. La numérotation du message désigne le rang ou identifie la paire fixe/candidat.
- Vérifier sur la station les vrais fichiers préparés. La version actualisée de l’atlas pour Vincent doit montrer au moins une série axiale et une série coronale de chaque tâche, avec sommaire et labels explicites. Annoter les cartes du Jacobien uniquement pour le lecteur du rapport. L’atlas précédent et Gradio servent à inspecter les cas, avec la mise à jour pTVreg et coronale à appliquer à la prochaine version.

### Fenêtrage et encodages

| Identifiant proposé | Canal R | Canal V | Canal B | Comparaison |
| --- | --- | --- | --- | --- |
| `gris_historique` | [−1000, 200] | [−1000, 200] | [−1000, 200] | Réglage de fenêtrage historique appliqué aux rendus natifs. |
| `gris_large_google` | [−1024, 1024] | [−1024, 1024] | [−1024, 1024] | Témoin direct de l’ablation multifenêtre. |
| `rgb_google` | [−1024, 1024] | [−135, 215] | [0, 80] | Triplet RGB. |
| `rgb_google_rb` | [0, 80] | [−135, 215] | [−1024, 1024] | Même contenu, canaux R et B échangés. |

Bornes en HU. Convertir sur la coupe native par écrêtage et mise à l’échelle entre 0 et 255. Garder la géométrie, la quantification des pixels, le format sans perte et le prétraitement constants. Vérifier R = V = B pour les gris et l’échange exact des canaux pour la permutation. La comparaison **gris large Google vs RGB Google** mesure l’apport de deux contrastes supplémentaires à fenêtre large commune. **RGB Google vs échange R/B** est le contrôle de sensibilité au codage. [Recette Google](https://arxiv.org/html/2604.05081v1#S2.SS3.SSS1)

### Forme de la requête

| Tâche / forme | Contenu d’une position | Fichiers pour 16 positions |
| --- | --- | ---: |
| Plausibilité | Un seul CT candidat. Les quatre encodages sont possibles. | 16 |
| Alignement en fusion | Même fenêtre scalaire sur le fixe et le candidat. **R = fixe, V = B = candidat**. Si un test compare fenêtre large et tissus mous, construire deux requêtes comparables. | 16 |
| Alignement côte à côte | Un seul fichier par position. **Fixe à gauche, candidat à droite**. Chaque panneau conserve ses trois canaux. | 16 |
| Alignement avec fichiers distincts | Image du fixe et image du candidat, avec leur rôle et une étiquette commune indiquant la position. L’encodage est identique sur les deux coupes. | 32 |
| Alignement A/B | Un fichier à chaque position avec deux panneaux candidats. Chaque panneau fusionne son candidat avec le même fixe. Présenter la paire deux fois en inversant les côtés. Ajouter une paire identique A/A pour observer les choix forcés. | 16 par requête |

La fusion encode deux CT avec une seule fenêtre. Pour comparer proprement **fusion vs côte à côte**, utiliser les mêmes pixels grisés et les mêmes positions. Pour comparer **côte à côte vs fichiers séparés**, réutiliser les mêmes deux coupes par position. Les modèles peuvent leur attribuer des budgets visuels différents. Enregistrer cette différence. Pour comparer gris et RGB en alignement, utiliser la fusion comme comparaison de disposition et appliquer le triplet complet aux **CT juxtaposés ou séparés**. Les étiquettes `SLICE n FIXED` et `SLICE n REGISTERED` sont dans le message, à proximité des images. Les mesures de vérité, les noms de variantes et les cartes restent en dehors du message.

## 4. Matrice des benchmarks 2D

Pour **chaque condition ci-dessous retenue dans le manifeste**, produire les deux orientations, puis tous les réglages applicables des six modèles de la section 5. Une comparaison à la fois fixe les autres paramètres. Par exemple, le contrôle R/B compare deux triplets dans un format donné. Les changements de couleur, de densité, de prompt et de groupement sont identifiés séparément.

| Bloc | Plausibilité | Alignement | Contraste et lecture |
| --- | --- | --- | --- |
| **Socle pTVreg** | Notes indépendantes sur CT candidats gris. Cas avec et sans plis mesurés. | Notes indépendantes des candidats sur les fusions grisées avec le CT fixe. | Tous les patients retenus et les cinq réglages. Comparaison par patient, 16 coupes par orientation. |
| **Courbe de gravité** | Notes sur le témoin et les niveaux de compression du même foyer, avec les coupes identiques. Option de détection explicite avec une catégorie incertaine si le schéma est figé en pilote. | — | Mesurer baisse de note, détection et fausses alertes. Comparer aux plis pTVreg à part. |
| **Gris, RGB et canaux** | Candidat seul dans les encodages prévus. | Côte à côte puis fichiers séparés, avec gris large Google et RGB Google. Contrôle R/B sur une disposition retenue et déclarée avant lancement. | Documenter une référence gris historique lorsque nécessaire. À géométrie constante, utiliser gris Google contre RGB Google pour isoler le triplet. |
| **Disposition** | — | Fusion, côte à côte, fichiers séparés en gris apparié. Rejouer le gris contre RGB à présentation fixe selon le bloc précédent. | Comparer sur les mêmes patients et mêmes positions. |
| **Préférence A/B** | — | Paires à différence de TRE mesurée, A/B et B/A. Contrôle A/A. Prévoir une règle de quasi-égalité de TRE gelée en pilote. | Bons choix dans les deux ordres, inversions, égalités, biais de côté, absences. |
| **Densité et groupement** | 8/16/32 ordonnées. En complément, mosaïque à trois coupes vs les mêmes trois panneaux séparés. | Même principe sur les fusions. | Densité, orientation et groupement sont des variables distinctes. Calculer la couverture effective du défaut. |
| **Placement des 16 coupes** | CT candidat gris. Comparer 16 positions réparties sur le volume à 16 positions guidées par le masque pulmonaire du fixe. | Même comparaison sur la fusion rouge/cyan, pour les mêmes candidats. | Répartir les 16 positions parmi les coupes atteignant au moins 5 % de la surface maximale du masque dans le plan. Appliquer cette règle dans les deux orientations. Garder les mêmes positions pour toutes les variantes d’un patient dans un bras. |
| **Ordre et repères** | 16 ordonnées contre les mêmes 16 mélangées. Repères présents ou absents dans un test distinct. | Idem sur les fusions. Sur les paires séparées, garder l’appariement et les rôles explicites. | Les fichiers et les autres réglages restent constants. |
| **Champ entier et zoom** | Comparer la série entière à un zoom prédéfini sur les mêmes emplacements et au même endroit pour le témoin et le déformé. | — | Rapporter le zoom ciblé comme une condition avec aide à la localisation. |
| **Consigne** | Une consigne commune sur l’anatomie visible du candidat. | Comparer, sur les mêmes images, la consigne actuelle à un barème d’alignement explicite, si le bloc dédié est retenu. | Un score qui s’étale davantage a du sens s’il améliore la discrimination, la précision de la justification ou la calibration. |

### Cohorte, budget et gel

- **Dix patients audités.** Les cas 1–2 sont utilisés pour la mise au point technique et le calibrage. Les cas 3–10 constituent le **comparatif exploratoire hors pilote**, déjà examinés dans l’historique du projet. On peut fournir un bilan descriptif avec les dix cas. D’éventuels cas 11–12 sont ajoutés après inventaire, audit des phases, des masques et des repères. Les patients sont les unités indépendantes et les variantes restent groupées par patient.
- Matrice complète des configurations : **2 orientations × 16 modes = 32** pour chaque condition 2D à un patient et un candidat donnés. À titre de repère, le socle pTVreg d’une tâche sur les dix patients comprend **50 × 32 = 1 600 requêtes** avant déduplication ou incompatibilités. Sur les huit cas hors pilote, il en comprend **40 × 32 = 1 280**. Les paires retournées, les niveaux de pli et les autres rendus ont leurs propres volumes. Calculer le budget à partir des lignes du manifeste et des latences mesurées.
- Après qualification des moteurs, **figer le format commun**, les identifiants, prompts, options, niveaux, critères de comparaison et périmètre des blocs. Si un moteur ne sait pas ingérer le format, consigner sa cause. Le format de repli s’applique à tous pour le socle commun. Une comparaison de capacité ou un format plus exigeant reste tracé par moteur.

## 5. Modèles et niveaux à qualifier

| Modèle | Quantification | Modes à tester | Interface à vérifier |
| --- | --- | --- | --- |
| Qwen3.8 27B | `Q4_K_M` | `false`, `low`, `medium`, `xhigh` | `think` dans Ollama. Vérifier `/api/show` et la valeur par défaut. |
| Gemma 4 31B | `Q6_K` | désactivé, activé | `enable_thinking` dans le gabarit réellement servi. |
| MiniCPM‑V 4.7 35B‑A3B | `Q6_K` | désactivé, activé avec gabarit officiel | Confirmer la version compatible `thinking/`, les mêmes tenseurs si possible et le projecteur. Prouver que le gabarit active réellement le canal de réflexion. |
| Nemotron 3 Nano Omni 30B‑A3B | `UD-Q5_K_S` | désactivé, activé | `enable_thinking` avec le moteur local et le gabarit retenu. |
| Tencent WeMM‑Ecom 35B‑A3B | `Q4_K_M` officiel | désactivé, activé | `enable_thinking` et projecteur compatible du checkpoint. |
| Muse Glimmer 30B | `Q4_K_XL` dynamique | `low`, `medium`, `high`, `xhigh` | `reasoning_strength` dans le gabarit. `low` conserve la réflexion. |

[Ollama](https://docs.ollama.com/capabilities/thinking) · [Gemma](https://gemma.ai/get-started/capabilities/thinking/) · [MiniCPM](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [Nemotron](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) · [Tencent](https://huggingface.co/tencent/WeMM-Ecom-35B-A3B) · [Muse](https://dev.meta.ai/docs/muse-glimmer/prompting)

**Prévol technique par modèle et par mode.** Identifier l’alias ou les fichiers GGUF exacts, quantification, projecteur, empreintes, moteur, révision et gabarit. Vérifier la capacité à charger le modèle et à encoder le nombre prévu d’images, leur ordre et leur résolution effective. Sonder 1, 16, puis 32 fichiers selon les bras. Consigner VRAM, parts GPU/CPU, contexte, jetons d’entrée et durée. Un paramètre accepté par l’API doit encore être contrôlé dans le gabarit et dans la réponse. Le mode demandé et le mode effectif sont deux champs du journal.

Pour la comparaison au sein d’un modèle, garder le même prompt, les mêmes entrées, paramètres d’échantillonnage et budget total de sortie à l’intérieur d’un bloc. Relever les sorties tronquées et garder les replays à plafond différent comme conditions propres. Les libellés de thinking entre familles ne sont pas des budgets calibrés entre eux. L’ancien Qwen à 4 096 jetons a tronqué cinq A/B en `xhigh`. [Résultats de l’essai thinking](../REPRISE.md#releases-et-campagnes-de-la-station)

## 6. Exécuter et conserver les preuves

1. **Préparation CPU.** Valider la convention des champs, produire les séries natives et les variantes, retrouver les coupes traversées et vérifier les fichiers échantillons sur la station. Livrer un manifeste ordonné des fichiers, des positions et de leurs empreintes. Garder un tableau des niveaux cibles et atteints, des masques et des statuts.
2. **Qualification sur la RTX 5090.** Confirmer les chemins des installations, le gabarit MiniCPM et le créneau prévu avec l’équipe. Exécuter sous le verrou partagé, un modèle à la fois. Préserver le stockage et les processus des autres groupes.
3. **Pilote cas 1–2.** Contrôler la validité des entrées et sorties, le format de repli éventuel, les plages de force, la capacité multimodale et les durées. Geler les critères et les comparaisons avant les cas 3–10. Enregistrer les fautes techniques par condition.
4. **Campagne reprenable.** Générer des identifiants stables, séquencer par modèle pour éviter les rechargements inutiles et écrire une ligne par tentative. Reprendre seulement les requêtes manquantes à paramètres et fichiers identiques. Une relance avec paramètres modifiés garde un identifiant distinct. Les réponses absentes, invalides ou tronquées ont des statuts distincts des notes et égalités.

| Table | À garder |
| --- | --- |
| Entrées et exécution | Identifiants opaques, patient/partition, variante, orientation, coupes et ordre, dimensions et empreintes, fenêtres, fusion/disposition, texte et version du prompt, tags, mode demandé/effectif, moteur et modèle exacts. |
| Sorties VLM | Réponse brute sur la station, statut JSON, `score` entier 0–100 et `reason` court; choix A/B/égalité en préférence, motif d’arrêt, plage de contexte, longueur de génération et validité. Le contenu de thinking et la justification finale restent distincts. |
| Mesures indépendantes | TRE, fraction de `J < 0`, taille, localisation, forme et visibilité, couverture des foyers par les coupes, orientation, norme de déplacement ajouté et identifiant du masque. |
| Coût | Chargement et inférence séparés, latence, jetons d’entrée et sortie, jetons visuels et thinking si disponibles, pic VRAM et placement CPU/GPU. |

Partager avec Pierre le suivi des versions, le contrat JSON et le traitement des erreurs. Conserver une consigne spécifique à chaque tâche. Les images, champs, repères et réponses individuelles restent sur la station. Les tableaux agrégés autorisés servent au rapport.

## 7. Présenter les résultats à Vincent

- **Montrer ce que voit le VLM.** CT candidat seul en plausibilité, fixe et candidat en alignement, une vraie série par orientation, fusion, côte à côte, fichiers séparés et A/B. Dessiner les masques et les repères uniquement dans les visuels d’analyse.
- **Alignement** : nuage **note du VLM vs TRE** et comparaison appariée des candidats d’un même patient. Afficher choix corrects, égalités, inversions, cas manquants et biais de position. Garder Spearman comme résumé secondaire. L’exemple Tencent **+0,45 global, 96/100 sur tous les recalages conventionnels** montre pourquoi il faut garder les points du nuage. [Exemple de figure](../REPRISE.md#releases-et-campagnes-de-la-station)
- **Plausibilité** : courbe de sensibilité sur les compressions avec la **fraction mesurée de `J < 0` en abscisse**, taux de détection par plage et variation de note par rapport au témoin. Afficher les points par patient, les effectifs et les fausses alertes. Présenter le résultat pTVreg sur des défauts réels du pipeline à côté. Distinguer le foyer hors des coupes, le foyer dans les coupes et le signe reconnu en relecture visuelle.
- **Axial vs coronal et réglages** : comparer à patients et conditions appariés. Relever si la coronale voit plus de défauts parce qu’elle traverse plus souvent les foyers ou parce que le signe est plus lisible. Pour le thinking, montrer qualité et coût de chaque niveau avec sa couverture. Garder les comparaisons exploratoires et les résultats déjà observés clairement datés.
- **Justifications** : vérifier sur les images exactes si le signe cité est visible et localisable. Présenter pour chaque famille de juge des succès et des échecs, y compris les notes plafonds, les égalités et les faux positifs. Les coupes et les tentatives répétées décrivent un même patient. Toute estimation d’incertitude doit regrouper ses observations.

**État avant exécution.** La banque pTVreg, l’audit et les mesures morphologiques sont disponibles. L’exemple de compression locale et l’affichage de coupes natives sont en place. Le générateur calibré sur toute la cohorte, les séries finales pTVreg axiales et coronales, la qualification complète des modes et les nouveaux benchmarks sont à exécuter selon ce protocole.
