# Protocole de départ — à geler après le pilote

Ces choix sont des choix techniques de l'équipe/agent, pas des exigences cliniques
validées. Ils sont dans `config.json`. Le pilote VLM n'a pas encore été exécuté.

## Données et conventions

DIR-Lab 4DCT : T00 fixe (inspiration), T50 mobile (expiration), 300 correspondances.
Les dimensions et espacements sont ceux de la [page officielle Emory](https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/downloads-and-reference-data/4dct.html).
Le total d'annotations décrit sur cette page peut dépasser les 300 repères du sous-ensemble
fourni ; ses moyennes publiées ne sont donc pas des valeurs attendues exactes pour ces fichiers.
Les données viennent du Drive du projet, sans changement de partage ; aucun droit de
redistribution supplémentaire n'est présumé. Citer Castillo et al. 2009, références sur cette page.

Les bruts sont lus en entiers 16 bits little-endian ; HU = valeur − 1024.
La correction est également décrite par le [lecteur MONAI](https://github.com/Project-MONAI/monai-physio/tree/main/data/DirLab-4DCT).
Les tableaux NumPy sont `z,y,x`, les annotations `x,y,z`, avec indexation à partir de 1.
Les coordonnées physiques valent `(indice−1) × espacement`. L'origine est nulle et les
axes natifs gardés sans inventer de direction DICOM/LPS. Les vues sont nommées suivant
ces axes, sans marqueurs gauche/droite radiologiques. Le code de lecture accepte les
noms officiels `_s.img`, `-ssm.img`, `.img` et `dirLab300` selon le cas.

Les patients 1–2 sont réservés au pilote (le cas 1 avait déjà été exploré historiquement),
3–6 au train, 7 à la validation et 8–10 au test. Phases, coupes et variantes d'un même
patient restent ensemble. Ne pas régler les paramètres sur les sorties du test.

## Banque et métriques

La grille de travail vise 2 × 2 × 2,5 mm, en conservant exactement l'étendue entre
centres des voxels extrêmes ; son espacement effectif est enregistré dans les NIfTI.
Les champs sont des vecteurs **xyz en millimètres** sur cette grille :
`T(x) = x + u(x)` va du fixe vers le mobile, et le CT recalé est `mobile(T(x))`.
Le calcul conventionnel ne voit jamais les annotations.

Neuf variantes par patient : identité ; translation artificielle de 8 mm ; rigide
optimisé ; B-spline 16 itérations/grille 40 mm ; B-spline 64/30 mm ; B-spline 192/10 mm ;
champ de ce dernier multiplié par 0,5 ou 1,5 ; perturbation sinusoïdale de 12 mm et
période 30 mm destinée à créer des plis. Les optimisations utilisent trois résolutions,
2048 échantillons et une graine fixe. Les paramètres de sortie et journaux elastix sont conservés.
`RandomSeed` est un [paramètre elastix documenté](https://elastix.dev/doxygen/classelastix_1_1ElastixBase.html).
Les défauts de la version installée apparaissent dans les journaux ; une autre version
ou une autre parallélisation peut produire des écarts numériques. La reprise réutilise
les champs sauvegardés, elle ne présume pas une identité bit à bit entre machines.
Les quatre recalages optimisés constituent les candidats d'apprentissage. Les cinq
contrôles/variantes restants servent aux évaluations et analyses de sensibilité.

Pour chaque optimisation, le recalage inverse est **optimisé séparément**. Pour les
contrôles, il est construit avec la perturbation opposée ; cela n'en fait pas un inverse
exact. La cohérence inverse compose `u(x)+v(x+u(x))` sur le domaine commun uniquement,
avec moyenne, 95e percentile et fraction du domaine couverte. Elle n'est ni `u+v` aux
mêmes indices, ni une preuve de qualité à elle seule (l'identité est parfaitement cohérente).

La TRE est la distance entre `T(repère fixe)` et le repère mobile, sur les 300 points,
avec interpolation trilinéaire. Aucune coordonnée hors domaine n'est écrêtée.
Le Jacobien est `det(I+du/dx)` en coordonnées physiques ; minimum et fraction ≤0 sont
rapportés dans tout le champ et dans un proxy d'air pulmonaire HU (−950,−250).
Ce proxy n'est pas une segmentation validée. Le Jacobien ne mesure pas tout le réalisme
anatomique. Un contrôle rigide peut changer les coupes observées ou le champ de vue :
sa plausibilité doit être interprétée en tenant compte de ces effets de rendu.

## Juges et rendus

Plausibilité : CT recalé seul, en gris. Alignement : fusion rouge=cible et cyan=recalé,
gris en cas de superposition. Fenêtre HU [−1000,200], interpolation bilinéaire et proportions
physiques conservées dans des panneaux 320 × 320 avec marges noires.
Trois positions axiales relatives 0,3/0,5/0,7 ; l'autre rendu ajoute une vue coronale
centrale et deux sagittales 0,4/0,6. Une requête reçoit un seul PNG RGB : 960 × 320
ou 960 × 640. Le budget de pixels et le nombre de vues diffèrent et sont tracés.
Aucun repère, mesure, nom de variante ni niveau de dégradation n'est transmis au juge.
Ce faible échantillonnage 2D ne couvre pas toutes les anomalies 3D.

Comparaison Ollama : MedGemma 4,3B, MedGemma 27B, Gemma4 8B déjà disponible comme
comparateur généraliste, et **qwen3.8:27b**, demandé. Gemma3 4B et Qwen3-VL 8B restent
des comparateurs possibles, non nécessaires au socle. Température 0, contexte 8192,
sortie 384 tokens, graine 32, thinking désactivé. Tags, digests complets, quantifications,
versions et paramètres du service sont dans `models.json`. Le placement GPU est relu
après chaque réponse ; une éventuelle exécution partielle sur CPU doit être rapportée.

**tencent/WeVisOne-VL-4B** est également inclus explicitement. Le [code Tencent](https://github.com/Tencent/WeVisOne-VL)
et la [fiche officielle](https://huggingface.co/tencent/WeVisOne-VL-4B) documentent des
tâches de perception structurée, pas notre score de recalage. Le snapshot complet,
y compris le décodeur de masques, est conservé. L'adaptateur expérimental utilise le
backbone textuel via Transformers, BF16 sans quantification ; le décodeur de pixels
n'est pas utilisé pour demander du JSON. Ce mode différent exige un essai de jugement
au pilote. Une sortie `None`, des boîtes ou du texte invalide ne deviennent jamais un
score. Un modèle sans jugement valide au pilote est signalé et écarté de la campagne
quantitative, avec réponses brutes et erreur conservées. Les coûts des deux moteurs
et quantifications ne sont pas directement attribuables à la seule architecture.

Un échauffement est séparé des mesures. Latence client et durées serveur sont distinctes ;
la VRAM est le total de la carte échantillonné toutes les 250 ms, incluant l'affichage.
Ce pic échantillonné peut manquer un pic bref et n'est pas une allocation exacte par modèle.
Des erreurs restent des statuts, sans score imputé et sans réparation silencieuse du JSON.

## Analyses et apprentissage

Les répétitions sont moyennées par entrée pour la performance et leur écart-type décrit
la stabilité. Spearman score/−TRE et AUROC d'alignement (bon ≤2 mm, mauvais ≥5 mm,
intermédiaires exclus de l'AUROC) sont des critères de recherche prédéfinis, non des seuils
cliniques. La plausibilité n'a pas de vérité clinique : son AUROC mesure uniquement
la séparation des contrôles intacts et des plis artificiels. Ne pas interpréter une faible
corrélation plausibilité/TRE comme un échec d'alignement. Les exemples synthétiques
peuvent rendre la discrimination plus facile ; examiner séparément les variantes optimisées.

Le bootstrap (2000 tirages) rééchantillonne les patients, avec toutes leurs variantes,
pas les coupes. Les sorties distinguent les partitions. Trois patients de test donnent
des incertitudes fragiles ; le nombre de variantes ne crée pas de nouveaux patients.
Les CSV de désaccords et figures servent à rechercher réussites et échecs, avec retour
aux rendus conservés sur le serveur. Les raisons VLM ne sont ni des avis cliniques ni
une explication fidèle démontrée de leur calcul interne.

Expérience aval : deux champs conventionnels par patient train, après le **même** filtre
numérique (fraction de Jacobien ≤0 ≤1 %), puis sélection par score d'alignement MedGemma
compact, tirage aléatoire ou oracle TRE. Même pool, même effectif de huit exemples,
même U-Net 3D et même budget de 400 étapes/graines 32,33,34. Le modèle compact est
choisi avant le test ; aucune optimisation d'ensemble, pondération ni PCA n'est nécessaire.
Le réseau prédit un champ xyz en mm, supervisé par MSE/10 mm plus lissage, sur une grille
64 × 96 × 96 ; ses sorties sont rééchantillonnées en conservant les unités physiques.
La validation du patient 7 choisit le checkpoint, puis les patients 8–10 sont évalués.
La comparaison des méthodes moyenne les graines par patient puis estime les différences
appariées par bootstrap patients. Cette architecture et ce très petit train constituent
une base expérimentale pédagogique, pas une méthode de recalage de référence.
