# Explorateur de plis pulmonaires

Interface Gradio locale des cas DIR-Lab 6 et 9. Chaque comparaison montre le CT recalé de référence, le CT modifié, le Jacobien négatif en rouge et la différence absolue en HU. Le contour jaune délimite le support de la compression contrôlée. En coronal, la tête est en haut et les indices z DIR-Lab augmentent vers les pieds. En axial, l’avant du patient est en haut. La droite du patient apparaît à gauche dans les deux plans.

Le réglage par défaut réapplique le champ au **CT mobile original**, sur la grille du CT fixe natif de **512 × 512** en axial. La coronale a 512 colonnes et 128 coupes en hauteur, avec restitution à l’échelle physique. Le champ et les mesures de Jacobien proviennent toujours de la grille de travail. Le rouge est projeté au plus proche voisin pour la visualisation. Le sélecteur de résolution permet de revenir au rendu sur la grille de travail de 249 × 249.

## Utilisation

- Cas 9 : comparer **force 0**, **1,25**, **1,70**, puis modifier les rayons en mm. Les coupes passent par le centre par défaut.
- Cas 6 : le mode **B-spline sans perturbation** montre le champ produit par l’algorithme. La différence HU mesure alors les écarts entre deux recalages du même volume.
- Pour localiser un changement subtil, garder le zoom et diminuer la valeur où la carte ΔHU sature. Déplacer la coupe axiale ou coronale pour remonter la zone en trois dimensions.

Le volume et le champ restent sur la station. Le calcul Python tourne sur CPU via une session SSH et renvoie les coupes affichées en PNG. L’application écoute sur `127.0.0.1`. Ses rendus transitent par son cache local temporaire, avec suppression automatique après 15 minutes pour les fichiers devenus anciens. Fermer le serveur local arrête sa connexion au calculateur. Cet explorateur sert à l’inspection des défauts et à la mise au point des hypothèses.

## Relance

Depuis ce dossier, avec Python 3.12, Gradio 6.5.1 et Pillow installés, et Tailscale disponible :

```powershell
python app.py --station latim-gpu --port 7860
```

Remplacer `latim-gpu` par son alias SSH ou son identifiant `utilisateur@hôte`. L’option `--ssh-key CHEMIN` permet d’indiquer sa clé personnelle. Le script `station.py` est déployé dans `/home/student/projets/groupe32/runs/explorateur-plis-local/` et s’exécute dans l’environnement de la release `20261106-7b5f15d85c19/recalage`.
