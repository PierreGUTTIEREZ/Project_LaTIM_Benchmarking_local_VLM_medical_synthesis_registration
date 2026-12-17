# Rapport du volet synthèse (campagne 2)

`rapport_synthese.pdf` : le rapport final du volet synthèse (13 pages), sur le modèle du rapport du recalage.

## Recompiler

Le fichier se compile avec XeLaTeX (polices et français via `fontspec` et `polyglossia`) :

```
latexmk -xelatex rapport_synthese.tex
```

## Recalculer les chiffres et les figures

Les figures de `fig/` et `chiffres.json` se regénèrent à partir des données du site et des analyses de la campagne 2 :

```
python analyse.py <dossier contenant index.json et data/ du site>
python make_figures.py <même dossier, qui contient aussi training_logs.txt> ../../results/v2/analysis
```

Les images de patients (`fig/*.png`) sont des coupes SynthRAD 2023 (licence CC BY-NC 4.0) déjà utilisées sur le site.
