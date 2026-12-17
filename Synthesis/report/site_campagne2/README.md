# Site du projet : les VLM comme juges d'images médicales

Rapport final des deux volets (synthèse de CT et recalage pulmonaire), sous forme de site
interactif, avec le diaporama de la recette. Onglets : conclusion, résultats de la synthèse,
explorateur des réponses, résultats du recalage, explorateur du recalage, méthode et U-Net, livrables et sources.

Pour le volet synthèse, pour chacun des 180 patients, on y
voit l'IRM et les 5 sCT exactement comme les VLM les ont reçus, le vrai CT (jamais montré aux VLM),
l'erreur réelle de chaque sCT, et la réponse complète de chaque modèle (18 795 réponses), avec sa
note.

## Ouvrir le site

Double-cliquer sur `index.html`. Tout fonctionne hors ligne, sans serveur ; seule la police (Geist)
vient de Google Fonts, avec une police système si la connexion manque.

## Contenu

| Élément | Rôle |
|---|---|
| `index.html` | la page : un seul fichier, six onglets |
| `data/cNN.json`, `data/cNN.js` | réponses des VLM et métriques, 6 patients par fichier ; le `.js` sert à l'ouverture directe depuis le disque |
| `presentation/` | diaporama de la recette (`index.html`, flèches pour naviguer, F plein écran) et sa version PDF |
| `code/` | copie du code du U-Net (`sct_generation/`), lue depuis l'onglet « Méthode et U-Net » |
| `recexp/` | explorateur du recalage : réponses des 7 VLM (`data.json`, et `data.js` pour l'ouverture depuis le disque) et planches d'images par cas et par vue |
| `recalage/`, `rapport-recalage.pdf` | figures et rapport du volet recalage |
| `site_images/` | une planche WebP par patient et par affichage : 3 coupes × 7 lignes (IRM, vrai CT, U-Net 50, U-Net 100, Li, Fu, Spadea), 297 fichiers, environ 50 Mo |
| `source/` | de quoi tout reconstruire (voir plus bas) |

## Reconstruire

1. Planches d'images, sur la station (il faut les volumes SynthRAD) :

   ```bash
   cd Synthesis/sct_generation
   uv run python ../report/site_campagne2/source/site_images.py
   ```

   puis copier `work/site_images/` dans `report/site_campagne2/site_images/`.

2. Données et page, sur n'importe quelle machine qui a `results/v2/` et le banc d'essai :

   ```bash
   cd Synthesis/pipeline
   uv run python ../report/site_campagne2/source/build_data.py
   uv run python ../report/site_campagne2/source/assemble.py
   ```

`build_data.py` lit `results/v2/judgements.csv`, les `testbench.csv` de
`sct_generation/work/testbench_v2/`, `dose_metrics.csv` et `results/v2/analysis/` ; les textes des
consignes viennent de `pipeline/config.py`. `assemble.py` insère le résumé (`source/index.json`)
dans `source/template.html` et écrit `index.html`. Si le code du U-Net change, recopier les
fichiers de `sct_generation/` dans `code/`.

Les exemples commentés (section « Six cas ») sont écrits à la main dans `template.html` (tableau
`EX`) : ils ont été vérifiés sur les planches, à revérifier si les données changent.


L'explorateur du recalage est reconstruit par `source/recalage/build_rec.py` à partir des journaux du groupe recalage (`runs/benchmark-ptvreg-20261126`, `runs/qwen4-ptvreg-20261204`) et des images converties en WebP.
