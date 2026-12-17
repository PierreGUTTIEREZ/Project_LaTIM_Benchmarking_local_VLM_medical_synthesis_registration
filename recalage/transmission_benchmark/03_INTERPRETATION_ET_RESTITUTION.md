# Interpréter et présenter les résultats à Vincent

Projet 32 · LaTIM / Vincent Jaouen · Transmission à l’agent · 26 novembre 2026

Le rapport décrit les **entrées réelles**, les **décisions des juges par patient** et les **limites observées**. Pour chaque résultat, relier une figure à une question et donner le nombre de patients, la tâche, le format, le modèle, le mode de thinking et la référence mesurée. Les notes de réunion rapportent les attentes de Vincent. Les choix ci-dessous sont la manière proposée d’y répondre.

## 1. Questions du client et figures attendues

| Question soulevée | Support à présenter | Raison |
| --- | --- | --- |
| Qu’est-ce que le modèle voit réellement ? | Une page d’exemples issus du manifeste. Montrer le CT candidat en plausibilité, les deux CT en alignement, la mosaïque entière et la série dans son ordre réel. Indiquer la taille, le nombre de fichiers, l’orientation et le sens des couleurs. | Une vignette seule ne montre ni la couverture du volume ni la différence entre une mosaïque et plusieurs images. Les labels `SLICE` sont du texte dans la requête. |
| Où sont les plis, et à partir de quelle gravité le juge les détecte-t-il ? | CT de départ, CT avec déformation, et carte du Jacobien mise à côté pour le lecteur. Ajouter la **courbe de détection vs fraction pulmonaire J < 0**, les points individuels de variation de note et les fausses alertes. | Vérifier que le modèle juge un défaut visible dans les coupes reçues. Distinguer un pli imposé sur de vraies images d’un pli spontané dont le champ a été vérifié. |
| Le score suit-il la qualité d’alignement ? | **Nuage note d’alignement vs TRE**, puis paires de recalages par patient, et tableau correct/égalité/inversion/incomplet. | Voir les plateaux, la dispersion et les patients qui contredisent la tendance. Mesurer directement l’utilité pour départager deux vrais recalages. |
| Les canaux RGB aident-ils ? | Comparer sur les mêmes coupes gris répété, triplet RGB et permutation. Montrer les trois plans en gris puis l’image RGB assemblée. En alignement, montrer aussi la fusion rouge/cyan et le côte à côte. | Le gain d’une recette multifenêtre et l’effet de la permutation répondent à deux questions. La couleur rouge/cyan d’une fusion code les rôles de deux CT. |
| Les grands modèles ou le thinking améliorent-ils le jugement ? | Même jeu de patients, tableau qualité/coût et courbes par niveau au sein de chaque modèle. Pour A/B, montrer les deux ordres et les cas où le choix suit le côté. | Distinguer un bon verdict, une égalité, une réponse manquante, un biais de position et une troncature. |
| Pourquoi le modèle a-t-il donné cette note ? | Une réussite et un échec par juge, avec la justification finale et l’image pertinente à côté. Annoter la région pour le lecteur après coup. | Une justification plausible peut être générique, contradictoire ou impossible à vérifier dans les coupes reçues. |
| Est-ce du 3D natif ? | Schéma simple des volumes NIfTI transmis, du rééchantillonnage et du recadrage NVIDIA, et quelques coupes tirées des vrais volumes pour le lecteur. | Un NIfTI, une mosaïque et une série de PNG sont trois représentations différentes. |

Atlas du benchmark final sur la station : `/home/student/projets/groupe32/runs/atlas-benchmark-final-20261126/atlas_benchmark_final.pdf`. Le sommaire indique les pages de plausibilité, d’alignement et de formats complémentaires. Dans le rapport de campagne, reprendre les entrées correspondant aux requêtes effectivement évaluées. Les images et les réponses individuelles restent dans l’environnement autorisé.

## 2. Alignement · lire les points et les paires avant la corrélation

### Figure principale

- **x** = TRE moyenne, en mm. **y** = note d’alignement, sur 100. Un point = une variante d’un patient dans une condition donnée. La TRE basse correspond à un bon alignement mesuré. L’évolution attendue de la note avec la TRE brute est décroissante.
- Faire des panneaux comparables entre modèles ou formats. Utiliser une couleur ou un symbole pour les vrais recalages, les contrôles artificiels et le non-recalé. Indiquer le nombre de patients et de points. Gérer la superposition des notes identiques avec transparence ou annotations. Si une échelle est zoomée pour rendre un plateau lisible, rendre cette décision visible.
- Montrer une vue avec les **recalages conventionnels**. Ajouter un graphique **apparié par patient** liant la note du B-spline précoce à celle de la référence améliorée, ou afficher `score(réf) − score(précoce)` selon l’écart de TRE. Une box plot peut résumer la distribution des écarts; garder les points, surtout avec huit patients.
- Option de tendance : afficher une droite ou une courbe uniquement si elle aide à lire la relation. Expliquer la pente en **points de note par mm**. Les axes, les valeurs extrêmes et les familles de cas peuvent faire varier l’apparence de la droite. Si un intervalle est calculé, conserver le regroupement par patient.

**Exemple déjà vérifié.** Tencent 4B atteint un Spearman orienté **+0,45** sur les 27 variantes du test initial. Ses **12 recalages conventionnels valent tous 96/100**. Les contrôles à 85 portent le signal visible. Le nuage rend ce comportement immédiatement lisible. [Figure Tencent](../REPRISE.md#releases-et-campagnes-de-la-station) · [Rapport initial](../REPRISE.md#releases-et-campagnes-de-la-station)

### Comptage des verdicts

Pour chaque patient, déterminer le favori à partir des TRE observées et de la règle de quasi-égalité définie avant le test. Compter séparément préférence correcte, inversion, égalité déclarée et paire incomplète. Pour A/B, rapporter en plus **suivi du bon candidat dans les deux ordres**, suivi du moins bon dans les deux ordres, choix répété du même côté, égalité dans au moins une orientation et absence de verdict. Un contrôle A/A vérifie si le modèle sait s’abstenir. En cas de référence géométrique quasi équivalente, publier le dénominateur de ce sous-ensemble.

**Exemple historique utile.** Qwen `medium` suit la référence dans les deux ordres sur **6/8** paires, alors que ses notes indépendantes classent correctement **4/8** paires. Présenter les deux modes de jugement dans des tableaux distincts. [Rapport Qwen](../REPRISE.md#releases-et-campagnes-de-la-station)

### Que signifie la remarque sur Spearman ?

Spearman résume l’ordre des observations. Un même coefficient peut accompagner des amplitudes de note différentes, une saturation à 100, des paquets d’égalités ou des contrôles très dégradés qui dominent la tendance. Un nuage conserve la position, les unités et les observations extrêmes. Une droite reste une description du nuage. L’association entre note et TRE sur des recalages observés ne permet pas à elle seule d’attribuer une cause. Pour isoler l’effet d’une recette, d’un prompt ou d’un pli, comparer les mêmes cas avec le facteur d’intérêt modifié et les autres paramètres figés. [Anscombe, Graphs in Statistical Analysis](https://www.sjsu.edu/faculty/gerstman/StatPrimer/anscombe1973.pdf)

Garder Spearman en résultat secondaire, en indiquant le sens utilisé. Si on formule la corrélation avec `−TRE`, appeler cela **Spearman orienté**. Si toutes les notes sont égales, signaler la corrélation indéfinie et montrer le plateau. Pour une AUROC, utiliser un seuil justifié et figé; l’absence d’une classe rend l’AUROC non calculable. Un seuil TRE est un critère géométrique du protocole.

## 3. Plausibilité · interpréter la gravité et la visibilité

- En abscisse, représenter la fraction **J < 0** dans le masque pulmonaire déclaré. Écrire **proxy HU** si c’est le domaine réellement utilisé. Les amplitudes en mm, J≤0 historique, taille de la zone et couverture donnent le contexte.
- En ordonnée, représenter la proportion de cas détectés et son dénominateur à chaque gravité. Afficher séparément le taux de fausses alertes sur le témoin intact et les contrôles rigide ou sans repli. Si le schéma produit un indicateur explicite, figer sa définition et la gestion des réponses incertaines. Avec seulement des notes, le signal historique est **candidat plié moins bien noté que le jumeau intact**, à nommer « pénalité ».
- Tracer aussi `score(intact) − score(perturbé)` avec les paires individuelles et les trajectoires par patient, puis un résumé. Donner l’échelle de gravité où la sensibilité devient utile pour des fausses alertes acceptables uniquement si le critère a été fixé et que les points le soutiennent.
- Contrôler les défauts hors des coupes, les petits foyers visibles sur une seule coupe, les effets de recadrage et la différence entre support couvert et artefact visuellement reconnaissable. Montrer un échec sur un défaut effectivement visible et un cas où la couverture explique une partie de l’échec si la vérification le permet.
- Montrer séparément les **foyers issus d’un champ de recalage**, les **perturbations localisées calibrées** et le **contrôle extrême périodique**. Un résultat sur les vagues régulières répond à la réaction à un contrôle grossier. La pertinence des signes présentés comme plausibles ou visibles doit être établie sur les coupes et avec Vincent.

Le résultat historique **8/8 contre 6/8** concernait une recette RGB accompagnée d’autres changements. Dans le nouveau bloc, les conclusions sur les canaux s’appuient sur les comparaisons appariées à préparation identique. [Résultat historique MedGemma](../REPRISE.md#releases-et-campagnes-de-la-station)

## 4. Effets du modèle, du prompt, du thinking et du coût

Pour une ablation, commencer par l’écart sur les mêmes patients et montrer la couverture des deux bras. Pour chaque modèle et niveau de thinking, présenter un point ou panneau contenant le nombre de jugements prévus, valides, tronqués ou manquants, l’indicateur de qualité, la latence médiane et le pic VRAM. Détailler le contexte, le budget de génération et le nombre de jetons réellement consommés s’ils sont exposés. Les réglages `medium` de deux familles peuvent représenter des mécanismes et des coûts très différents.

Le second prompt mérite un résultat s’il améliore **le classement par patient** ou la précision des justifications. Une dispersion de notes plus large se lit avec les inversions, égalités et fausses alertes. Indiquer si une variation porte sur le texte à images fixes ou sur l’ensemble disposition + légende.

Présenter MedGemma 1.5 4B comme référence compacte, avec exactitudes, limites et coût sur les mêmes cas. Si une configuration est meilleure sur cet échantillon, décrire le critère, la différence et son incertitude. Toute conclusion sur l’effet de la **taille seule** demanderait un contrôle de la famille, de la quantification, du préentraînement et du moteur.

Les **patients** sont les unités indépendantes. Les coupes, variantes, répétitions et les deux orientations A/B sont des mesures répétées. Rapporter effectifs, résultats par patient et intervalles descriptifs pour les contrastes appariés. Si un bootstrap est utilisé, rééchantillonner les patients avec leurs observations. Éviter une précision apparente fondée sur plusieurs milliers de requêtes. Déclarer les cas 1–2 vus pour régler et 3–10 déjà examinés dans l’historique. Les nouveaux patients éventuellement disponibles doivent être identifiés comme tels. L’accord statistique reste exploratoire si les effectifs sont faibles.

## 5. Qualifier les justifications et assembler le rapport

1. Sélectionner des jugements selon une règle annoncée. Inclure réussites, inversions, égalités, notes au plafond, fausses alertes et plis manqués. Garder la même répartition de types de cas entre juges si possible.
2. Coder si le détail est observable dans les vues exactes, localisé, cohérent avec la note et avec la tâche. Identifier aussi les justifications génériques, les contradictions et les échos du prompt. Relire la phrase complète pour distinguer une détection et une négation. Avec deux lecteurs, consigner l’accord et l’arbitrage. Ne qualifier de clinique que les lectures faites et documentées par les personnes compétentes.
3. Pour chaque extrait, légender modèle, format, note, région et mesure de référence pertinente. Le `reason` est l’explication donnée à l’utilisateur. Le réglage de thinking et le canal interne d’inférence servent à mesurer l’effet et le coût du mode.
4. Structurer **Méthodes** autour de la cohorte auditée, des réels pixels reçus, des fenêtres, du format et de la matrice figée. Structurer **Résultats** autour des graphiques précédents et de la couverture, puis **Discussion** autour des limites observées. Traiter la synthèse de Pierre comme un volet distinct qui partage le contrat d’entrée, la validation du juge et les méthodes de restitution.

**Avant de rendre** : relier chaque chiffre à sa requête et à son dénominateur; vérifier que chaque image correspond à son manifeste; indiquer les contrastes prévus, les compléments exploratoires et les conditions non exécutées. Conserver les cas qui contredisent la tendance.
