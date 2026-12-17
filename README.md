# Benchmarking de VLM locaux pour juger la synthèse et le recalage d'images médicales

> **Projet Commande Entreprise, IMT Atlantique × LaTIM (UMR 1101)**
> Sujet A : *Benchmarking de VLM locaux pour l'analyse de résultats de synthèse et de recalage d'images médicales par IA en cancérologie.*

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Ollama](https://img.shields.io/badge/VLM-Ollama%20(local)-black)
![Status](https://img.shields.io/badge/status-termin%C3%A9%20(d%C3%A9cembre%202026)-brightgreen)

---

## Sommaire

1. [En une phrase](#en-une-phrase)
   - [Résultats et livrables](#résultats-et-livrables)
2. [Contexte](#contexte)
3. [Question de recherche](#question-de-recherche)
4. [Les deux volets du projet](#les-deux-volets-du-projet)
5. [Principe du juge VLM](#principe-du-juge-vlm)
6. [Données](#données)
7. [Modèles VLM évalués](#modèles-vlm-évalués)
8. [Métriques](#métriques)
9. [Installation](#installation)
10. [Démarrage rapide](#démarrage-rapide)
11. [Organisation du dépôt](#organisation-du-dépôt)
12. [Planning](#planning)
13. [Bonnes pratiques et règles du projet](#bonnes-pratiques-et-règles-du-projet)
14. [Confidentialité et éthique](#confidentialité-et-éthique)
15. [Références](#références)
16. [Équipe et encadrement](#équipe-et-encadrement)
17. [Glossaire](#glossaire)

---

## En une phrase

Nous cherchons à savoir si un **modèle vision-langage (VLM) exécuté localement** peut servir de **juge automatique** de la qualité d'une image synthétisée (pseudo-CT) ou d'un champ de recalage, **sans accès à la vérité terrain**, et quel modèle juge le mieux, à quel coût.

### Résultats et livrables

**Réponse courte : pas encore comme juge autonome.** Les VLM locaux repèrent les défauts grossiers, mais ne départagent pas deux résultats proches, et leur note change avec la présentation de l'image. Aujourd'hui, un VLM est un premier filtre sous contrôle humain, pas un contrôle qualité.

| | Synthèse IRM → CT | Recalage pulmonaire |
|---|---|---|
| Données | SynthRAD2023, cerveau, 180 patients (60 en test) | DIR-Lab, 8 patients de test, 5 recalages pTVreg chacun |
| VLM évalués | 7 modèles locaux de 27 à 36 milliards de paramètres | 7 modèles locaux |
| Meilleur juge | Gemma 4 31B : corrélation de rang 0,54 avec la vraie erreur, 86 % des paires bien classées | au mieux 71 paires sur 122 bien classées (Muse Glimmer) |
| Grands écarts | 94 % de paires bien classées au-delà de 50 HU d'écart | déformations grossières vues 16 fois sur 16 |
| Petits écarts | 49 % sous 10 HU, soit le hasard | plis réels rarement signalés |
| Juge simple sans image | 96 % des paires (ordre moyen des générateurs), mieux que tout VLM | une corrélation de pixels fait au moins aussi bien |

Livrables :

- **Site du projet** (conclusion, deux volets, explorateurs des 18 795 réponses de synthèse et des 6 180 réponses de recalage) : [`Synthesis/report/site_campagne2/`](Synthesis/report/site_campagne2/), à ouvrir avec `index.html`.
- **Rapport du volet synthèse** (13 pages) : [`Synthesis/report/site_campagne2/rapport-synthese.pdf`](Synthesis/report/site_campagne2/rapport-synthese.pdf), sources LaTeX dans [`Synthesis/report/rapport_synthese/`](Synthesis/report/rapport_synthese/).
- **Rapport du volet recalage** (17 pages, avec l'analyse mécaniste) : [`Registration/rapport-recalage.pdf`](Registration/rapport-recalage.pdf).
- **Présentation de la recette** (28 diapos) : [`Synthesis/report/site_campagne2/presentation/`](Synthesis/report/site_campagne2/presentation/), en HTML, PDF et PowerPoint.
- **Code** : [`Synthesis/`](Synthesis/) pour la synthèse, [`recalage/`](recalage/) pour le recalage, avec un README par dossier.
- **Résultats bruts** (toutes les notes et explications des VLM) : [`Synthesis/results/v2/`](Synthesis/results/v2/).

---

## Contexte

En radiothérapie, l'imagerie pilote tout le traitement :

| Modalité | Apport | Limites | Rôle en radiothérapie |
|---|---|---|---|
| **CT** | géométrie, densité électronique | faible contraste des tissus mous, irradiation | planification, calcul de dose |
| **IRM** | contraste des tissus mous (T1/T2/FLAIR) | pas de densité électronique, distorsions | délinéation, suivi |
| **CBCT** | imagerie embarquée au moment du traitement | artéfacts (scatter, cupping) | guidage, adaptation |

Ces modalités sont complémentaires. Elles posent deux problèmes d'IA :

- **La synthèse.** Le workflow *MRI-only* génère un **CT synthétique (sCT ou pseudo-CT)** à partir de l'IRM, ou à partir du CBCT, pour éviter un scanner supplémentaire. Le sCT doit être réaliste **et** dosimétriquement fidèle.
- **Le recalage.** Il aligne deux images, par exemple un poumon en inspiration et en expiration. La « bonne » déformation est **latente** : il n'existe pas de vérité terrain directe. Contrairement à la segmentation, les méthodes **conventionnelles** par optimisation restent souvent supérieures au deep learning. Nous les utilisons donc comme **oracle** pour produire des champs de référence.

Dans les deux cas, les annotations de référence sont rares ou absentes. On s'appuie sur des **surrogates** (TRE, Jacobien, gamma, DVH, etc.), et nous voulons savoir si un VLM peut compléter ou approcher ces indicateurs.

---

## Question de recherche

> Peut-on utiliser un **VLM local** comme *juge automatique* de la qualité d'une prédiction (image synthétisée, champ de déformation) **sans accès à la vérité terrain** ?
> Si oui, **quel modèle** juge le mieux, et **à quel coût** (temps, VRAM) ?

Hypothèses à tester :

- Un VLM **spécialisé médical** (`medgemma`) juge-t-il mieux qu'un VLM **généraliste plus gros** (`qwen3-vl:30b`) ?
- Un VLM qui juge bien une tâche jugera-t-il bien les autres (juge *transversal*) ?
- Le filtrage par le juge apporte-t-il un **gain mesurable en aval** ?

---

## Les deux volets du projet

### Volet 1 : Synthèse (IRM → CT, CBCT → CT)

**Objectif :** juger le **réalisme** du sCT et sa **pertinence clinique**, puis corréler ce jugement avec les métriques image et dosimétriques.

1. Générer ou récupérer des pseudo-CT de qualité variée : un U-Net entraîné par nos soins, gardé à différents stades d'entraînement, et trois modèles pré-entraînés publiés (FedSynthCT-Brain : Li, Fu, Spadea, via [SlicerModalityConverter](https://github.com/ciroraggio/SlicerModalityConverter)).
2. Calculer les métriques image : **MAE, PSNR, SSIM**.
3. Calculer les métriques aval : **gamma analysis (2 %/2 mm)**, écarts de **DVH**, D<sub>max</sub>, D<sub>mean</sub>. Faute de plans cliniques dans SynthRAD2023, on optimise un plan (photons et protons, cible sphérique) sur le vrai CT avec [pyRadPlan](https://github.com/e0404/pyRadPlan), puis on le recalcule sur chaque sCT.
4. Faire juger chaque sCT par les VLM (score 0–100 et justification).
5. Corréler score VLM, métriques image et métriques de dose.

### Volet 2 : Recalage déformable du poumon

**Objectif initial :** filtrer les champs de déformation **réalistes** pour entraîner un modèle supervisé.

Ce qui a été fait (détails dans [`recalage/README.md`](recalage/README.md) et le [rapport du recalage](Registration/rapport-recalage.pdf)) :

1. Recaler les CT d'expiration sur ceux d'inspiration de DIR-Lab avec **pTVreg** (variation totale), méthode conventionnelle non supervisée qui sert d'**oracle de champs**. Une banque `itk-elastix` a aussi été produite.
2. Couvrir la gamme de qualité en faisant varier le nombre d'itérations par niveau : 5 candidats par patient, de 20/10/5 à 60/40/20.
3. Calculer les surrogates : **TRE** sur 300 points de repère, **déterminant du Jacobien** (pliage si négatif), **cohérence inverse**.
4. Rendre chaque résultat en PNG (fusion rouge/cyan, mosaïque, série de coupes, choix A/B) et faire juger l'alignement et la plausibilité par les VLM.
5. Mesurer l'accord entre les notes des VLM, la TRE et les plis, puis sonder les représentations internes des modèles (analyse mécaniste).

Non fait, faute de temps : le **filtrage** des champs suivi du réentraînement d'un modèle supervisé (étape 6 du plan initial). Le jugement trop faible des VLM sur les petits écarts le rendait de toute façon peu prometteur.

> ⚠️ Un champ peut *paraître* lisse et pourtant être faux. Le jugement du VLM est toujours croisé avec des indices numériques : Jacobien négatif, pliage, incohérence inverse.

---

## Principe du juge VLM

```
 ┌──────────────┐    ┌──────────────────┐    ┌──────────────┐    ┌───────────────────┐
 │ Image +      │ →  │ Rendu PNG lisible│ →  │ VLM local    │ →  │ JSON {score,      │
 │ prédiction   │    │ (overlay, grille,│    │ (Ollama)     │    │        reason}    │
 │ (sCT, champ) │    │  fusion, légende)│    │ température 0│    └─────────┬─────────┘
 └──────────────┘    └──────────────────┘    └──────────────┘              │
                                                                           ▼
             Surrogate « vrai » (TRE, SSIM, gamma…) ──────────►  Spearman / Pearson / AUROC
             (JAMAIS montré au VLM)                               → leaderboard → filtrage
```

Points clés :

- **Notation à l'aveugle** : la vérité terrain et les surrogates ne sont jamais montrés au VLM, ni dans l'image ni dans le texte.
- **Sorties structurées obligatoires** : le schéma JSON est imposé avec le paramètre `format` d'Ollama (décodage contraint). Il ne suffit pas de « demander gentiment » du JSON, car les petits modèles s'en écartent.
- **Déterminisme** : `temperature = 0`.

Exemple minimal :

```python
import json, ollama

SCHEMA = {
    "type": "object",
    "properties": {
        "score":  {"type": "integer", "minimum": 0, "maximum": 100},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
}

resp = ollama.chat(
    model="medgemma:4b",
    messages=[{
        "role": "user",
        "content": "Rate the anatomical realism of this synthetic CT slice from 0 to 100.",
        "images": ["renders/sct_001.png"],
    }],
    format=SCHEMA,                  # JSON garanti
    options={"temperature": 0},     # déterministe
)
result = json.loads(resp["message"]["content"])
```

Boucle de benchmark (pseudo-code) :

```python
for model in VLM_MODELS:
    for item in testbench:                         # (image, prédiction, surrogate_vrai)
        png = render(item.image, item.prediction)
        rep = ollama.chat(model=model,
                          messages=[{"role": "user", "content": PROMPT, "images": [png]}],
                          format=JUDGEMENT_SCHEMA,
                          options={"temperature": 0})
        score = json.loads(rep["message"]["content"])["score"]
        log(model, item.id, item.surrogate, score, latency, vram)   # → CSV
# puis : spearman(score, surrogate), auroc, leaderboard, filtrage
```

---

## Données

| Jeu de données | Tâche | Contenu | Métriques associées |
|---|---|---|---|
| **SynthRAD2023** | Synthèse | 540 paires IRM–CT et CBCT–CT, pelvis et neuro ; **utilisé : IRM–CT cerveau, 180 patients** | MAE, PSNR, SSIM, gamma, DVH |
| **DIR-Lab** | Recalage | 4D-CT pulmonaire, paires inspiration/expiration avec points de repère ; **utilisé : 10 cas, dont 8 en test** | TRE, Jacobien |
| **COPDgene** | Recalage | CT pulmonaires inspiration/expiration avec points de repère ; non utilisé | TRE, Jacobien |
| **POPI** | Recalage | 4D-CT pulmonaire avec points de repère ; non utilisé | TRE, Jacobien |

> Les données sont mises à disposition sur la station de calcul et **ne sont pas versionnées dans ce dépôt**. Il faut respecter les licences et conditions d'utilisation de chaque jeu de données (usage recherche, citation).

---

## Modèles VLM évalués

Ils sont exécutés en local via [Ollama](https://ollama.com) sur une **RTX 5090 (32 Go de VRAM)**. Les petits modèles (`moondream`, `llava`, `medgemma:4b`, `qwen3-vl:8b`) ont servi à la campagne 1 et à la mise au point. La campagne 2 de synthèse a évalué 7 modèles de 27 à 36 milliards de paramètres :

| Modèle | Remarque |
|---|---|
| `gemma4:31b` | meilleur juge en synthèse |
| `qwen3.8:27b` | |
| `qwen3.6:35b-a3b` | |
| `nemotron3:33b` (Nemotron 3 Nano Omni) | |
| `qwen3-vl:32b` | |
| `qwen3-vl:30b` | |
| `medgemma:27b` | seul modèle spécialisé médical, dernier du classement en test |

Deux modèles prévus n'ont pas de résultats en synthèse : Muse Glimmer 30B a renvoyé des réponses vides, et MiniCPM-V 4.7 n'a pas pu être lancé. Le volet recalage a utilisé sa propre liste de 7 modèles, dont Muse Glimmer, Qwen 4 et MiniCPM-V : voir le [rapport du recalage](Registration/rapport-recalage.pdf).

---

## Métriques

### Pour évaluer les prédictions (surrogates)

| Tâche | Métrique | Signification |
|---|---|---|
| Synthèse | **MAE** (HU) | erreur absolue moyenne entre sCT et CT réel |
| Synthèse | **PSNR**, **SSIM** | fidélité du signal et similarité structurelle |
| Synthèse | **Gamma (2 %/2 mm)** | concordance dosimétrique entre plan sur CT et plan sur sCT |
| Synthèse | **DVH**, D<sub>max</sub>, D<sub>mean</sub> | écarts de dose sur les structures |
| Recalage | **TRE** (mm) | erreur résiduelle sur les points de repère après recalage |
| Recalage | **Déterminant du Jacobien** | plausibilité du champ (pliage si ≤ 0) |
| Recalage | **Cohérence inverse** | le champ aller-retour revient-il à l'identité ? |

### Pour évaluer le juge VLM

| Métrique | Question posée |
|---|---|
| **Spearman ρ** | le classement du VLM suit-il celui du vrai surrogate ? |
| **Pearson r** | relation linéaire entre score et surrogate |
| **AUROC** | le juge sépare-t-il les prédictions « acceptables » (par ex. TRE < 2 mm) des autres ? |
| **Coût** | temps par image et VRAM utilisée |

> Référence de comparaison : **SegAE** (ISBI 2026) atteint une corrélation de 0,902 avec le Dice en segmentation, pour 0,06 s par masque 3D.

---

## Installation

> Les calculs tournent sur la station distante (RTX 5090), accessible via **Tailscale**.

### 1. Environnement Python

L'environnement du volet Synthèse est géré par [`uv`](https://docs.astral.sh/uv/) : `Synthesis/pyproject.toml` liste les bibliothèques et `Synthesis/uv.lock` fige leurs versions, dont le PyTorch compilé pour CUDA 13 qu'exige la RTX 5090. Pas de `pip install` à la main, qui installerait un PyTorch sans GPU.

```bash
cd Synthesis
uv sync                                                              # installe l'environnement
uv run python -c "import torch; print(torch.cuda.is_available())"   # doit afficher True
```

Le détail, commande par commande, est dans [`Synthesis/Mode d'emploi du volet Synthèse.html`](Synthesis/).

Le volet recalage a son propre environnement (Python 3.12), décrit dans [`recalage/README.md`](recalage/README.md).

### 2. Ollama et les modèles

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull moondream      # test rapide de la chaîne complète
```

Les modèles de la campagne 2 et leur téléchargement sont listés dans [`Synthesis/pipeline/README.md`](Synthesis/pipeline/README.md). Sur la station partagée, vérifier `ollama list` avant de télécharger : la plupart sont déjà en cache.

### Antisèche Ollama

```bash
ollama list                          # modèles installés
ollama pull <modele>                 # télécharger un modèle
ollama run  <modele> "prompt" img.png  # test interactif
ollama ps                            # modèles chargés en mémoire
ollama stop <modele>                 # décharger de la VRAM
ollama rm   <modele>                 # supprimer du disque
```

---

## Démarrage rapide

Lire un volume médical et le préparer pour l'affichage :

```python
import SimpleITK as sitk
import numpy as np

img = sitk.ReadImage("case.nii.gz")                  # volume 3D
print(img.GetSize(), img.GetSpacing(), img.GetOrigin(), img.GetDirection())

arr = sitk.GetArrayFromImage(img)                    # numpy : (z, y, x)
arr = np.clip(arr, -1000, 1000)                      # fenêtrage CT (HU)
arr = (arr - arr.min()) / (np.ptp(arr) + 1e-8)       # normalisation [0, 1]
```

Tester un VLM sur une image :

```bash
ollama run moondream "Describe this image." ./renders/example.png
```

---

## Organisation du dépôt

```
.
├── README.md
├── Synthesis/                    # volet 1 : synthèse IRM → CT
│   ├── Mode d'emploi du volet Synthèse.html   # guide complet et tutoriel pas à pas
│   ├── pyproject.toml, uv.lock   # environnement Python (uv), versions figées
│   ├── sct_generation/           # sCT (U-Net + modèles pré-entraînés), métriques, rendu PNG
│   ├── pipeline/                 # appels Ollama, benchmark des VLM, analyse (leaderboard)
│   ├── results/                  # notes des VLM et résultats agrégés (campagne 2 dans v2/)
│   └── report/
│       ├── site_campagne2/       # site final des deux volets, rapport synthèse et présentation
│       └── rapport_synthese/     # sources LaTeX et scripts du rapport de synthèse
├── recalage/                     # volet 2 : code du recalage DIR-Lab / pTVreg et benchmark des VLM
└── Registration/                 # volet 2 : rapport PDF du recalage
```

Les données et tout ce qui en est dérivé (volumes pré-traités, checkpoints, sCT, PNG) restent sur la station, dans des dossiers `work/` exclus de git.

---

## Planning

| Semaine | Thème | Livrable principal |
|---|---|---|
| **S1** | Littérature et prise en main des données | Fiches de lecture, réponses aux questions de brainstorming, notebook de manipulation |
| **S2** | Banc d'essai, rendu et premier juge VLM | Prédictions de qualité variée, surrogates, PNG, premier modèle qui note |
| **S3** | Benchmark multi-modèles et corrélations | Leaderboard (Spearman / Pearson / AUROC, temps, VRAM) et figures |
| **S4** | Boucle de filtrage et restitution | Comparaison aux témoins (oracle, aléatoire), rapport, présentation |

**Bilan (décembre 2026) :**

- [x] Banc d'essai de qualité variée (synthèse et recalage)
- [x] Rendus PNG et juges VLM
- [x] Benchmark des modèles et leaderboard
- [x] Filtrage en synthèse, comparé aux témoins oracle et aléatoire
- [ ] Filtrage des champs de recalage, réentraînement et évaluation de la TRE : non fait
- [x] Rapports, site et présentation de la recette

---

## Bonnes pratiques et règles du projet

- **Jamais de fuite de la vérité terrain** vers le VLM, ni dans l'image ni dans le prompt.
- **Commencer petit** : valider toute la chaîne sur quelques images avec `moondream` avant le benchmark complet.
- **Tout journaliser dans un CSV** (modèle, id, surrogate, score, latence, VRAM). Un résultat non enregistré est un résultat perdu.
- **Fixer les graines** aléatoires, **figer les versions** des modèles et des bibliothèques.
- **Surveiller la VRAM** : décharger un modèle (`ollama stop`) avant d'en charger un plus gros.
- **Éviter le biais de prompt** : une consigne suggestive pousse le modèle à toujours approuver. Tester des formulations neutres.
- **Corrélation ≠ causalité** : un juge corrélé au surrogate n'est pas forcément cliniquement fiable.
- **Commits réguliers** et messages explicites.

---

## Confidentialité et éthique

- **Confidentialité** : les données médicales ne quittent pas la machine. C'est la raison d'être des VLM *locaux* : aucune API externe, aucun envoi d'image.
- **Aucune donnée patient dans ce dépôt** : seuls le code, les configurations et les résultats agrégés sont versionnés.
- **Éthique** : le juge VLM est un **outil d'aide à la recherche**, pas un dispositif de décision clinique. Aucun score ne doit être présenté comme une vérité médicale. Les biais (artéfacts, population, formulation du prompt) sont discutés dans le rapport.

---

## Références

- Castro *et al.*, « Causality matters in medical imaging », *Nature Communications*, 2020.
- Bourbonne, Jaouen *et al.*, « Dosimetric Validation of a GAN-Based Pseudo-CT Generation for MRI-Only Stereotactic Brain Radiotherapy », *Cancers*, 2021.
- Vishnevskiy *et al.*, « Isotropic Total Variation Regularization of Displacements in Parametric Image Registration », *IEEE TMI*, 2017.
- Jaouen *et al.*, « Regularized directional representations for medical image registration », 2021.
- Chen *et al.*, « Large-Scale Label Quality Assessment for Medical Segmentation via a Vision-Language Judge and Synthetic Data » (SegAE), *ISBI 2026*, [arXiv:2601.14406](https://arxiv.org/abs/2601.14406).
- Hering *et al.*, « Learn2Reg », *IEEE TMI*, 2023.
- Huijben *et al.*, « SynthRAD2023 challenge report », *Medical Image Analysis*, 2024.
- Raggio *et al.*, « FedSynthCT-Brain: A federated learning framework for multi-institutional brain MRI-to-CT synthesis », *Computers in Biology and Medicine*, 2025, [doi:10.1016/j.compbiomed.2025.110160](https://doi.org/10.1016/j.compbiomed.2025.110160). Modèles Li, Fu et Spadea utilisés via [SlicerModalityConverter](https://github.com/ciroraggio/SlicerModalityConverter) (usage recherche uniquement).
- Becher *et al.*, pyRadPlan, portage Python de matRad (DKFZ, licence BSD-3), [github.com/e0404/pyRadPlan](https://github.com/e0404/pyRadPlan) : calcul et optimisation de dose. Gamma calculé avec [PyMedPhys](https://docs.pymedphys.com/).
- Menze *et al.*, « The Multimodal Brain Tumor Image Segmentation Benchmark (BraTS) », *IEEE TMI*, 2015.

**Outils :** [MONAI](https://monai.io) · [SimpleITK](https://simpleitk.org) · [Ollama](https://ollama.com) · [itk-elastix](https://github.com/InsightSoftwareConsortium/ITKElastix)

---

## Équipe et encadrement

- **Encadrant :** Vincent Jaouen, IMT Atlantique, Département Data Science / LaTIM, UMR 1101
- **Équipe (Sujet A) :** Pierre GUTTIEREZ, Rime AOUINA, Florian LAFFONT, Elias HASNAOU, Nourane KHALFALLI, Gerhaldine SUAREZ et  Moemen ZGUEM 

Projet réalisé dans le cadre de l'UE **Projet Commande Entreprise**, IMT Atlantique, 2026.

---

## Glossaire

| Terme | Définition |
|---|---|
| **VLM** | *Vision-Language Model* : modèle qui regarde une image et répond en texte |
| **sCT / pseudo-CT** | CT synthétique généré depuis une autre modalité (IRM, CBCT) |
| **Recalage** | estimation d'un champ de déplacement qui aligne deux images |
| **Oracle** | méthode de référence (ici conventionnelle) qui produit des champs de bonne qualité |
| **Surrogate** | indicateur indirect de qualité utilisé faute de vérité terrain |
| **TRE** | *Target Registration Error* : écart entre points de repère après recalage (mm) |
| **Jacobien** | déterminant du gradient du champ ; un pliage apparaît s'il est négatif |
| **Gamma analysis** | test de concordance dosimétrique (par ex. 2 %/2 mm) |
| **DVH** | histogramme dose–volume |
| **MAE / PSNR / SSIM** | métriques de fidélité d'image |
| **Spearman / AUROC** | métriques pour évaluer la qualité d'un juge |
| **Structured Outputs** | contrainte de sortie JSON via un schéma (paramètre `format` d'Ollama) |
| **VRAM** | mémoire de la carte graphique |
