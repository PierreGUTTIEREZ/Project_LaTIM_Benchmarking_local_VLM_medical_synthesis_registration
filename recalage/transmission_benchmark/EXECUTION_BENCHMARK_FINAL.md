# Exécuter le benchmark pTVreg

Le [protocole scientifique](PROTOCOLE_BENCHMARK_FINAL.md) définit les deux tâches et les comparaisons. `final_benchmark.py` prépare les entrées, vérifie les gabarits, qualifie les moteurs, exécute les requêtes et produit les figures. Les commandes suivantes s’exécutent sur `latim5090`.

## Banque, manifeste et atlas

Les chemins des modèles et du moteur d’inférence désignent le cache préparé sur la station. Le CSV provient de la campagne historique ou de [l’audit CPU](../REPRISE.md#outils-ptvreg). Le dossier de sortie créé ci-dessous est à conserver pour la reprise.

```bash
# Depuis recalage/, après l’installation du README
b="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
registration="${LATIM_REGISTRATION_DIR:-$HOME/registration}"
r=$(mktemp -d "$b/runs/reprise-ptvreg.XXXXXX")
cache="$b/cache/vlm-20261125"
py=.venv/bin/python
export MPLCONFIGDIR="$r/mpl-cache"

audit="$b/runs/audit-ptvreg-20261126/audit_ptvreg_50.csv"
bank="$r/bank-v3"
"$py" final_benchmark.py prepare --source "$registration" --audit "$audit" \
  --output "$bank" --cases 1,2
"$py" final_benchmark.py prepare --source "$registration" --audit "$audit" \
  --output "$bank" --calibration "$bank/calibration.json" --cases 3,4,5,6,7,8,9,10
```

La banque conserve les volumes rééchantillonnés et les mesures par patient dans `CaseN/case.json`. Le fichier `calibration.json` fige la graine, les rayons de 18 à 28 mm, la permutation équilibrée des axes, le plafond de 28 mm de déplacement ajouté et la tolérance de 25 % sur le volume cible. Les forces sont évaluées sur une grille puis densifiées autour des cibles. Les niveaux hors tolérance restent signalés dans `missing`. Le CT témoin et ses variantes sont rejoués depuis le même champ pTVreg quantifié à 0,01 voxel et le même T50 natif. `replay` quantifie l’écart avec le CT pTVreg livré. Les coupes et les mesures de visibilité géométrique figurent pour les deux plans dans le manifeste. Le zoom utilise trois coupes autour du centre, aux mêmes positions pour tous les volumes du foyer et son témoin, en plein champ ou sur un champ de 128 mm.

```bash
"$py" final_benchmark.py inventory "$cache" "$r/inventory.json"
"$py" final_benchmark.py cpu-templates "$cache" "$r/cpu-templates"
"$py" final_benchmark.py manifest --inputs "$bank" --output "$r/series16-orientation-v2" \
  --cases 1,2,3,4,5,6,7,8,9,10 --common series16 --historical "$b/runs/bank-v1" --workers 4
"$py" final_benchmark.py atlas "$r/series16-orientation-v2/manifest.json" "$r/Atlas_entrees_VLM_orientation_corrigee.pdf"
```

Le manifeste conserve le PNG et son empreinte, l’ordre des fichiers et le message exact. L’atlas montre séparément les tâches et orientations. Les repères `SLICE` apparaissent dans le message. Les couleurs et contrastes suivent le protocole. Une mosaïque assemble trois panneaux natifs. Les PNG, atlas, réponses et justifications individuelles restent sur la station.

## Qualification et exécution reprenable

Utiliser le créneau partagé et le fichier de réservation déjà prévu par le projet. Remplacer la variable par le chemin du fichier de réservation du créneau convenu. La réservation et le verrou sont vérifiés par `gpu.py`, qui contrôle également l’occupation de la carte au démarrage. Utiliser le code d’une seule version pendant une campagne.

```bash
reservation=/chemin/de/la/reservation-convenue.json
quality="$r/qualification"
"$py" final_benchmark.py qualify --cache "$cache" --output "$quality" --reservation "$reservation"
common=$("$py" final_benchmark.py freeze "$quality" "$r/format_fixe.json")
manifest="$r/$common-orientation-v2/manifest.json"
if [ ! -f "$manifest" ]; then
  "$py" final_benchmark.py manifest --inputs "$bank" --output "$r/$common-orientation-v2" \
    --cases 1,2,3,4,5,6,7,8,9,10 --common "$common" --historical "$b/runs/bank-v1"
fi
published="${manifest%.json}-placement.json"
if [ ! -f "$published" ]; then
  "$py" final_benchmark.py placement "$manifest" "$bank" "$registration/archives_anciens_scripts/masques"
fi
strong="${published%.json}-strong.json"
if [ ! -f "$strong" ]; then
  "$py" final_benchmark.py extend-strong "$published" "$bank" "$r/bank-strong"
fi
manifest="$strong"
"$py" final_benchmark.py budget "$manifest" "$r/budget.json" --quality "$quality"

"$py" final_benchmark.py run --cache "$cache" --manifest "$manifest" --quality "$quality" \
  --freeze "$r/format_fixe.json" --output "$r/pilot" --partition pilot \
  --blocks core --reservation "$reservation"
"$py" final_benchmark.py report "$manifest" "$r/pilot" "$r/rapport-pilote"
```

Avant d’exécuter les cas 3–10, vérifier dans le rapport pilote la validité des sorties, la couverture des formats et les durées. Les résultats hors pilote emploient le format et les paramètres figés après ces contrôles.

```bash
"$py" final_benchmark.py run --cache "$cache" --manifest "$manifest" --quality "$quality" \
  --freeze "$r/format_fixe.json" --output "$r/exploratory" --partition exploratory \
  --reservation "$reservation"
"$py" final_benchmark.py report "$manifest" "$r/exploratory" "$r/rapport"
```

La qualification utilise des PNG distincts aux dimensions des requêtes. Elle teste séparément `series32` (32 coupes) et `pairs32` (16 positions avec les repères `FIXED` puis `REGISTERED`). Elle vérifie l’ordre et le rendu du gabarit, les modes distincts, les réponses JSON, la présence de thinking et la lecture des images. Le contrôle CPU valide le chargement et le rendu des gabarits llama.cpp. La qualification GPU mesure aussi la durée, la VRAM échantillonnée, les compteurs de jetons et le contexte. Les journaux de llama.cpp conservent le placement et les informations exposées par le projecteur. Les jetons visuels et de thinking séparés dépendent de ce qu’expose le moteur.

Une invocation de `run` traite tous les modèles et modes sélectionnés dans une partition, avec un modèle chargé à la fois. Pour une réservation courte, `--models qwen` ou `--limit 10` permettent une reprise incrémentale avec le même dossier et la même matrice. Chaque résultat terminé est synchronisé sur disque. Le délai des requêtes est borné par le créneau. Une requête interrompue par un délai dépassé reste à reprendre et son incident est journalisé. Une panne propre à un serveur llama.cpp laisse les autres modèles avancer. Un changement du manifeste, de qualification ou de paramètres exige un autre dossier. Les formats incompatibles, dont `pairs32` le cas échéant, sont journalisés sans note imputée. Le budget de sortie est de 8 192 jetons dans un contexte de 32 768. Le seuil de quasi-égalité A/B est de 0,05 mm, déclaré avant les notes. Les A/B utilisent, par patient, la paire la plus écartée en TRE, la paire adjacente la plus proche et un témoin candidat identique. Les deux paires comparatives sont présentées dans les deux ordres.

Le rapport produit des nuages note–TRE et note–fraction pulmonaire, une figure de détection selon la gravité, les écarts appariés par patient, les choix A/B et un tableau des coûts et statuts par configuration. La relecture de visibilité et des raisons se fait sur les PNG exacts de la station. `pending_visual_review` indique un relevé à compléter à l’œil. Les intersections géométriques du Jacobien sont déjà mesurées dans les deux orientations.

## Contrôles réalisés le 26 novembre

- La banque `bank-v3` contient 50 recalages pTVreg vérifiés et 150 volumes de la série graduée, témoins compris. Les 20 foyers artificiels ont atteint les six niveaux cibles dans la tolérance de 25 %.
- Sur les 24 recalages ayant un foyer pulmonaire, les 16 axiales en traversent au moins un dans 21 cas et les 16 coronales dans 20 cas. Le plus grand foyer est traversé dans 18 et 10 cas respectivement. Ces intersections sont géométriques. La visibilité anatomique reste à relire.
- Les cinq moteurs llama.cpp ont chargé leurs poids et leurs projecteurs sur CPU. Le contrôle a vérifié l’ordre des deux images de test et des gabarits distincts pour chaque mode. L’alias Qwen, sa quantification, le gabarit et ses capacités déclarées ont été vérifiés via Ollama. Les qualifications GPU et les réponses aux CT restent à produire.
- Le témoin de compression et les foyers à 900 mm³ des cas 1 et 8 ont été contrôlés en recalculant le Jacobien sur tout le champ. Les mesures et les intersections concordent avec celles du calcul local. Les HU des variantes sont identiques à ceux du témoin hors de la boîte où agit la compression.
- Le format candidat `series16` totalise 3 860 entrées uniques. Les 16 modes portent le plafond à 61 760 requêtes avant qualification. Le socle des deux tâches représente 3 200 requêtes.

## Orientation corrigée le 27 novembre

Les 20 volumes fixes et mobiles pTVreg correspondent voxel par voxel aux fichiers bruts DIR-Lab après conversion HU. L’en-tête NIfTI indique un indice z croissant vers la tête, alors que DIR-Lab place l’origine au coin droit, antérieur et supérieur. Pour le rendu, les coupes axiales ont l’avant en haut et suivent l’ordre tête-pieds. Les coronales ont la tête en haut et suivent l’ordre antérieur-postérieur. Dans les deux plans, la droite du patient est à gauche. Les positions dans le manifeste sont des distances le long de l’axe natif à partir de l’indice zéro. [Documentation originale DIR-Lab](https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/_files/format-document.pdf)

La campagne utilise le manifeste `series16-orientation-v2/manifest.json` ou le repli `mosaic3-orientation-v2/manifest.json` selon la qualification. Le PDF de référence est `Atlas_entrees_VLM_orientation_corrigee.pdf`.

Le contrôle des deux manifestes retrouve les mêmes empreintes pour les 1 930 séries axiales et vérifie la rectification sur 32 coupes coronales échantillonnées. Les 29 935 PNG du nouveau manifeste ont passé la vérification SHA-256. Le détail est dans `series16-orientation-v2/verification.json`.

## Comparaison du placement ajoutée le 28 novembre

Le manifeste `manifest-placement.json` ajoute le bloc `placement`. Il compare deux séries ordonnées de 16 coupes pour chaque patient, recalage, orientation et tâche. Le premier bras reprend les entrées historiques de 16 positions sur tout le volume. Le second répartit les 16 positions sur les coupes dont la surface pulmonaire atteint au moins 5 % du maximum dans ce plan. La règle utilise le masque du T00, et la géométrie de chaque image est celle de la coupe thoracique entière. Le CT candidat seul en gris et les fusions rouge/cyan en gris servent à cette comparaison, avec les consignes d’origine.

Les 200 entrées du premier bras sont réutilisées. Les 200 nouvelles entrées ajoutent au maximum 3 200 requêtes. Après qualification, `--blocks placement` isole la comparaison. Un pilote peut sélectionner ensemble `--blocks core placement`.

Le masque du cas 10 contient une bande d’air à l’extérieur du thorax. Les indices Y à partir de 418 sont exclus du masque de sélection et du domaine pulmonaire employé pour le Jacobien. Les références du manifeste enrichi sont recalculées sur ce domaine à partir des champs pTVreg et des compressions déjà préparées. Le classement d’alignement du cas 10 utilise la TRE sur repères.

La vérification retrouve 200 paires et 3 200 nouveaux PNG dont les SHA-256 ont été contrôlés. Avec le masque nettoyé pour la sélection, le bras volume entier contient 82 coupes coronales et 22 coupes axiales sans poumon sur 160 positions par plan. Le bras guidé par le masque en contient zéro dans les deux plans. Le contrôle est dans `verification-placement.json`.

## Prévol CPU et état GPU le 28 novembre

Les deux manifestes enrichis sont prêts et contrôlés dans `series16-orientation-v2/` et `mosaic3-orientation-v2/`. Chacun contient 4 060 entrées et couvre les 200 paires de placement. Les fichiers `readiness.json` consignent respectivement 32 185 et 31 619 PNG vérifiés. Les deux branches contiennent 400 entrées de 16 paires de fichiers et 200 entrées de 32 coupes simples. Le plus gros message à 32 fichiers représente environ 14,4 Mo de JSON encodé sur le réseau local. Cette mesure porte sur le transport du message.

Les gabarits des cinq modèles llama.cpp ont passé les deux tests à 32 fichiers sur CPU. Une simulation du lanceur, sur 112 requêtes avec les fichiers de la station et des réponses simulées, a couvert les six modèles et les seize modes. Elle a vérifié l’enregistrement d’un format incompatible et la reprise sans duplication. Les sept tests ciblés passent. La qualification GPU reste nécessaire pour mesurer l’encodage vision, la VRAM et le temps par requête. La carte partagée était occupée au contrôle.

Le plafond de la matrice est de 64 960 requêtes avant qualification et choix du périmètre pilote. Les cas 3 à 10 représentent 51 968 requêtes à eux seuls. À une moyenne hypothétique d’une seconde par requête, la matrice complète prendrait déjà environ 18 heures. Le budget réel doit être chiffré à partir du pilote.

## Compressions fortes

La banque historique est dans `bank-v3`. Les volumes supplémentaires sont dans `bank-strong`. Les manifestes `manifest-placement-strong.json` complètent la courbe existante dans les deux formats communs. Le code réutilise le champ corrigé du témoin et les mêmes centres, rayons et axes. Il mesure les plus grands foyers aux cibles de 2 000, 4 000 et 6 000 mm³, avec un plafond de 28 mm de déplacement ajouté. Les cibles non atteintes sont signalées dans `strong.json` et dans le manifeste. Les PNG de la courbe utilisent les mêmes positions et fenêtres que leurs témoins. Les figures zoomées servent à la lecture.

Les cibles de 2 000 et 4 000 mm³ sont atteintes pour chacun des 20 foyers. Celle de 6 000 mm³ est atteinte pour 16 foyers sur 20. Le plafond du benchmark passe à 66 752 requêtes, dont 1 792 pour les 56 nouveaux volumes. Les deux manifestes et les empreintes de leurs PNG ont été vérifiés. Pour comparer les niveaux jusqu’à 6 000 mm³, rapporter aussi les résultats sur les 16 foyers communs. Pour ce niveau, les 16 axiales traversent le plus grand foyer dans 16 cas sur 16 et les 16 coronales dans 14 sur 16. Le repli à trois coupes le traverse dans 4 sur 16 en axial et 5 sur 16 en coronal. Indiquer cette couverture lors de l’interprétation de la courbe.

## Campagne continue convenue le 29 novembre

Elias a confirmé l’accord des autres utilisateurs pour une campagne sans échéance fixe, avec interruption si le GPU doit être libéré. La réservation de la session `g32-recalage-continu-20261129` a `end: null` et conserve l’accord, le verrou et le contrôle d’occupation au démarrage. La reprise utilise `exploratory/` et les 997 requêtes enregistrées. `migration.json` documente la modification du contrôle de réservation et vérifie l’identité du manifeste, de la qualification et des moteurs. Une interruption propre dans cette session permet de relancer `launch.sh` avec la même réservation et le même dossier de résultats.

Pour régénérer l’extension sur la station avec les volumes source disponibles :

```bash
"$py" final_benchmark.py prepare-strong "$bank" "$registration/archives_anciens_scripts/masques" \
  "$r/bank-strong" --cases 1,2,3,4,5,6,7,8,9,10
for layout in series16 mosaic3; do
  dst="$r/$layout-orientation-v2"
  "$py" final_benchmark.py extend-strong "$dst/manifest-placement.json" "$bank" "$r/bank-strong"
  "$py" final_benchmark.py verify "$dst/manifest-placement-strong.json" "$dst/readiness-strong.json"
done
```
