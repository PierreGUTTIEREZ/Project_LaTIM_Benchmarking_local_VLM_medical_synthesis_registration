# Évaluation des VLM sur des séries de coupes DIR-Lab

**Protocole de travail du 12 novembre 2026.** Évaluer directement les jugements VLM sur les recalages `itk-elastix`. Le U-Net et la sélection de champs pour son entraînement sont hors périmètre. Commencer par les cas **1–2**, puis appliquer le protocole figé aux cas **3–10**. Les premiers résultats de cet essai restent à produire.

## 1. Question et comparaisons

Sur une même paire de CT, les notes du VLM distinguent-elles deux vrais recalages de qualité différente ? Une série de 16 coupes aide-t-elle par rapport à la mosaïque historique ? L’ordre des coupes apporte-t-il quelque chose à images identiques ?

| Format | Entrée d’une requête | Comparaison |
| --- | --- | --- |
| `mosaic3` | Un PNG avec les 3 vues axiales historiques à 30, 50 et 70 % de la hauteur | Point de comparaison à rejouer avec le même checkpoint que les séries |
| `axial16` | 16 images axiales individuelles à intervalles réguliers, dans l’ordre des indices `z` croissants | `axial16` contre `mosaic3` mesure l’effet du nouveau format, qui change aussi la couverture et le budget visuel |
| `axial16_shuffled` | Les 16 mêmes fichiers, présentés dans un ordre mélangé | `axial16` contre `axial16_shuffled` mesure l’effet de l’ordre de présentation à couverture identique |

La recette CT de MedGemma 1.5 utilise des séries axiales. **16 coupes** est le choix du projet pour ce pilote. Le modèle reçoit chaque série dans **une seule requête** et produit **une note globale par volume et par tâche**. [Recette CT de Google](https://arxiv.org/html/2604.05081v1#S2.SS3.SSS1)

## 2. Entrées à réutiliser

DIR-Lab 4DCT, T00 fixe et T50 mobile, avec 300 correspondances de repères par patient. L’audit du 12 novembre sur la station a recalculé la TRE des **100 champs directs** (90 variantes initiales et 10 références améliorées) et vérifié **354 empreintes SHA-256**. L’écart maximal sur la TRE moyenne enregistrée est inférieur à `0,000001 mm`.

Réutiliser cinq variantes par patient. Garder les noms ci-dessous dans le manifeste d’analyse.

| Variante | Origine | Rôle |
| --- | --- | --- |
| `identity` | T50 sans recalage sur la grille de travail | Point de départ de l’alignement et témoin anatomique |
| `bspline_early` | B-spline `itk-elastix`, 16 itérations et grille de contrôle nominale de 40 mm | Recalage conventionnel à comparer à la référence |
| `reference` | Rigide → affine → B-spline avec NCC et ROI HU, réglage choisi sur les cas 1–2 | Recalage conventionnel de meilleure TRE dans cette banque |
| `rigid_control` | Translation artificielle du T50 de 8 mm selon `x` | Contrôle d’un décalage global avec préservation de la forme |
| `fold` | Perturbation sinusoïdale ajoutée au champ B-spline | Contrôle de déformation sévère avec des plis |

Sur `latim5090`, la base est `~/projets/groupe32`. Les entrées sont sous `data/prepared/`, les variantes initiales sous `runs/bank-v1/caseNN/` et les références des cas 3–10 sous `runs/supplement-20261106/bank/caseNN/reference/`. Pour les cas 1 et 2, récupérer le champ direct dans `runs/supplement-20261106/development/ncc_masked/caseNN/`. Il a été calculé sur une grille plus fine. Rééchantillonner ses vecteurs en millimètres sur le `fixed.nii.gz` de `bank-v1` et appliquer ce champ au `moving.nii.gz` de la même banque pour produire le recalé dans le nouveau dossier de campagne. Les TRE attendues sur cette grille sont **1,0060 mm** (cas 1) et **1,0095 mm** (cas 2). La TRE de `bspline_early` est respectivement **1,7858 mm** et **2,4252 mm**. [Conventions et banque initiale](PROTOCOLE.md#banque-et-métriques) · [Préparation des références](REPRISE.md#releases-et-campagnes-de-la-station)

## 3. Préparation des rendus et des requêtes

1. Utiliser une seule grille du fixe par patient pour toutes les variantes. Vérifier dimensions, espacement, origine et direction du CT recalé par rapport au fixe avant de générer les rendus. Les champs directs suivent la convention `fixe → mobile` en millimètres physiques.
2. Reprendre le rendu de `render.py` avec fenêtre HU `[−1000, 200]`, proportions physiques, interpolation et panneaux de `320 × 320`. Garder les positions historiques pour `mosaic3`. Pour `axial16`, sélectionner les indices `numpy.rint(numpy.linspace(0, Nz - 1, 16))`, où `Nz` est le nombre de coupes axiales sur la grille de travail. Vérifier que les 16 indices sont distincts. Utiliser ces mêmes niveaux pour toutes les variantes et les deux tâches du patient.
3. Pour `axial16_shuffled`, utiliser une permutation reproductible des 16 fichiers, déterminée avec une graine fixée (proposition `32`) et conservée dans le manifeste. Vérifier que cette permutation diffère de l’ordre axial. Réutiliser les mêmes fichiers image, avec les mêmes empreintes. Le VLM reçoit l’ordre de présentation par la liste des images. Les fichiers et le texte présentés ne révèlent ni les indices `z` d’origine ni le type de variante.
4. Pour **l’alignement**, envoyer une fusion par coupe, rouge pour le fixe et cyan pour le recalé. Demander si les structures correspondantes coïncident. Pour **la plausibilité**, envoyer le recalé seul en gris. Demander si la forme et la continuité des structures sont plausibles. Faire deux requêtes distinctes. Garder les TRE, repères, Jacobien et étiquettes de qualité dans les données d’analyse.
5. Reprendre les deux prompts de `judges.py` en remplaçant leur mention de la mosaïque par une formulation neutre sur les vues fournies. Garder le même texte par tâche pour les trois formats. Conserver le contrat `{"score": entier de 0 à 100, "reason": justification de 1 à 240 caractères}`. Valider le JSON et conserver les sorties brutes. Un échec reçoit un statut d’erreur et la note reste absente.

## 4. Pilote et extension

- **Avant GPU.** Adapter le manifeste et le juge à une liste ordonnée d’images (une pour `mosaic3`, 16 pour les autres formats). Vérifier la géométrie des rendus et le passage des 16 images avec des fixtures synthétiques. Tracer les identifiants des requêtes, l’ordre et les empreintes des images. Sur la station, créer un nouveau dossier de campagne sous `runs/` et lire `~/vqa/README_STARTUP.md`. Les données et rendus médicaux restent sur la station.
- **Modèles.** Commencer avec `google/medgemma-1.5-4b-it`, via un checkpoint et un processeur dont la révision est vérifiée. Le checkpoint exact reste à confirmer sur la station. Appliquer ensuite la même matrice à `qwen3.8:27b`, déjà inventorié, puis à `tencent/WeVisOne-VL-4B`. Pour Tencent, adapter le juge Transformers existant à la liste d’images et conserver sa génération contrainte au schéma JSON. Figer par modèle la révision, le moteur, la quantification, le contexte, les paramètres de génération et le validateur.
- **Cas 1–2.** Sur un créneau GPU coordonné, vérifier pour chaque modèle que le moteur traite les 16 images sans troncature. Contrôler le nombre d’images au prétraitement quand il est exposé et faire un essai synthétique avec des images distinctes, dont une information recherchée en fin de série. Enregistrer le nombre de tokens si disponible, la latence après échauffement et le pic VRAM mesuré. La matrice minimale compte **60 requêtes par modèle** (`2 × 5 × 3 × 2`), soit **180 pour les trois modèles**, avec une réponse prévue par entrée.
- **Passage aux cas 3–10.** Une fois les rendus vérifiés, le traitement des 16 images confirmé et les deux tâches exécutées sur les trois formats, figer le manifeste, les prompts et les paramètres. Étendre à **240 requêtes par modèle** (`8 × 5 × 3 × 2`), soit **720 si les trois modèles passent le pilote**, dans le créneau autorisé. La décision d’étendre dépend de la validité technique du pilote. Le classement observé sur deux patients est descriptif, y compris si les notes restent constantes. Consigner les formats incompatibles par modèle. Conserver un point de reprise après chaque requête, avec des relances bornées et les erreurs enregistrées.

L’essai GPU suit les conditions de [l’espace recalage](AGENTS.md) et du [guide de la station partagée](REPRISE.md). Les cas 8–10 ont déjà été examinés dans les essais précédents. Présenter cette extension comme **exploratoire** et garder les résultats du pilote à part.

## 5. Analyse et restitution

1. **Alignement, critère principal.** Pour chaque patient, modèle et format, calculer `score(reference) − score(bspline_early)` et vérifier le sens attendu avec les TRE mesurées. Compter les classements corrects, les égalités, les inversions et les paires incomplètes. Comparer les formats sur les mêmes patients. Rapporter aussi la différence de note entre la référence et le CT sans recalage. Tencent donnait **96/100 aux 12 recalages conventionnels** du test historique. Vérifier si les séries réduisent ces égalités et améliorent le classement selon la TRE. [Benchmark historique](REPRISE.md#releases-et-campagnes-de-la-station)
2. **Plausibilité.** Rapporter `score(identity) − score(fold)` et `score(rigid_control) − score(identity)`. On attend une pénalité pour les plis et une note proche après translation si le contenu anatomique visible est comparable. Vérifier l’effet du recadrage sur ce contrôle. Présenter le taux de plis comme une mesure du champ. Ces contrôles mesurent la réaction à des défauts identifiés.
3. **Bilan.** Restituer un tableau par patient et format, les agrégats par modèle, les réponses invalides, la latence et la VRAM. Montrer quelques désaccords et indiquer si l’avantage de `axial16` apparaît sur les vrais recalages ou surtout sur les contrôles. Interpréter `axial16` contre `axial16_shuffled` comme un test de sensibilité à l’ordre, à images identiques. Le patient reste l’unité de comparaison.

Le livrable contient le manifeste figé, les commandes de lancement et de reprise, les résultats agrégés et un court rapport. Les artefacts médicaux et les réponses brutes restent dans le dossier de campagne sur la station.
