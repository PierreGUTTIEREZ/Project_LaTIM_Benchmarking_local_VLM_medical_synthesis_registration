"""Figures du rapport de synthèse (campagne 2). Usage : python make_figures.py <site> <analyses v2>"""
import json, sys, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SITE, V2 = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['CMU Serif', 'Computer Modern Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'cm', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'savefig.bbox': 'tight'})
BLUE, ORANGE, GREY, RED = '#1f6f8b', '#c0621a', '#9a9a9a', '#b3261e'
C = json.load(open('chiffres.json'))
NAMES = {'gemma4:31b': 'Gemma 4 31B', 'qwen3.8:27b': 'Qwen 3.8 27B', 'qwen3.6:35b-a3b': 'Qwen 3.6 35B-A3B', 'nemotron3:33b': 'Nemotron 3 Nano Omni',
         'qwen3-vl:32b': 'Qwen3-VL 32B', 'qwen3-vl:30b': 'Qwen3-VL 30B-A3B', 'medgemma:27b': 'MedGemma 27B', '(référence) ordre des générateurs': 'Juge sans image (ordre des générateurs)'}
def save(f, n): f.savefig(f'fig/{n}.pdf'); plt.close(f)

# 1. classement sur le test
rows = list(csv.DictReader(open(f'{V2}/test/leaderboard.csv')))
rows.sort(key=lambda r: float(r['spearman_intra']))
f, ax = plt.subplots(figsize=(6.3, 2.9))
for i, r in enumerate(rows):
    v, lo, hi = float(r['spearman_intra']), float(r['spearman_intra_ci_low']), float(r['spearman_intra_ci_high'])
    ref = r['model'].startswith('(')
    col = GREY if ref else (ORANGE if r['model'] == 'gemma4:31b' else BLUE)
    ax.barh(i, v, color=col, height=.62); ax.plot([lo, hi], [i, i], color='#222', lw=1.1)
    ax.text(hi + .015, i, f'{v:.2f}'.replace('.', ','), va='center', fontsize=8.5)
ax.set_yticks(range(len(rows)), [NAMES[r['model']] for r in rows]); ax.axvline(0, color='#444', lw=.8)
ax.set_xlim(-.1, 1); ax.set_xlabel('Corrélation de rang à anatomie égale (spearman_intra), intervalle à 95 %')
save(f, 'classement_test')

# 2. paires par écart
b = C['bands']; lab = ['< 10 HU', '10 à 30 HU', '30 à 50 HU', '> 50 HU']
f, ax = plt.subplots(figsize=(5.6, 2.2))
for i, (v, n) in enumerate(b):
    ax.barh(i, v, color=GREY if i == 0 else BLUE, height=.6); ax.text(v + 1, i, f'{v:.0f} %  ({n} paires)'.replace('.', ','), va='center', fontsize=8.5)
ax.axvline(50, color='#222', ls='--', lw=.9); ax.text(50.5, 3.45, 'hasard', fontsize=8)
ax.set_yticks(range(4), lab); ax.invert_yaxis(); ax.set_xlim(0, 115); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel('Part des paires où le meilleur sCT reçoit la meilleure note (%)'); ax.set_ylabel('Écart d’erreur')
save(f, 'ecarts')

# 3. U-Net 100 : note contre erreur
pts = C['u100_pts']; x = [p[0] for p in pts]; y = [p[1] for p in pts]
f, ax = plt.subplots(figsize=(4.6, 3.0))
ax.scatter(x, y, s=16, color=BLUE, alpha=.75, edgecolor='none')
for p in pts:
    if p[2] in ('1BC036', '1BA141'):
        ax.scatter([p[0]], [p[1]], s=46, facecolor='none', edgecolor=RED, lw=1.4)
        ax.annotate(f'{p[2]} · {p[0]:.0f} HU'.replace('.', ','), (p[0], p[1]), xytext=(8, 8) if p[0] < 100 else (-8, 8), textcoords='offset points', ha='left' if p[0] < 100 else 'right', fontsize=8, color=RED)
ax.set_xlabel('Erreur réelle du sCT U-Net 100 (MAE sur les 3 coupes, HU)'); ax.set_ylabel('Note de Gemma 4 (/100)'); ax.set_ylim(0, 100)
save(f, 'unet100')

# 4. courbes d’apprentissage
L = []
for line in open(f'{SITE}/training_logs.txt'):
    if line.startswith('l1:'): L.append([float(v) for v in line[3:].split()])
L = np.array(L) * 4024  # perte L1 sur l’intervalle normalisé [-1024, 3000] HU
f, ax = plt.subplots(figsize=(4.6, 2.6))
for i, l in enumerate(L): ax.plot(range(1, 101), l, color=BLUE, alpha=.35, lw=.9, label='un groupe' if i == 0 else None)
ax.plot(range(1, 101), L.mean(0), color=ORANGE, lw=1.8, label='moyenne des 5 groupes')
ax.set_yscale('log'); ax.set_xlabel('Époque'); ax.set_ylabel('Perte L1 d’entraînement (HU)'); ax.legend(frameon=False, fontsize=8)
ax.set_yticks([30, 50, 100, 200, 400], ['30', '50', '100', '200', '400'])
save(f, 'apprentissage')
print('moyenne epoque 1, 50, 100 :', [round(L.mean(0)[i], 1) for i in (0, 49, 99)])

# 5. robustesse
rob = [('Le modèle (7 VLM), sCT et format fixes', 55), ('La fenêtre d’affichage, sCT et consigne fixes', 20), ('U-Net 50 contre U-Net 100 (5,5 HU d’écart réel)', 17.5),
       ('La consigne, sCT et affichage fixes', 10)]
f, ax = plt.subplots(figsize=(5.8, 2.2))
for i, (l, v) in enumerate(rob):
    ax.barh(i, v, color=ORANGE if i == 0 else BLUE, height=.6); ax.text(v + 1, i, f'{v:g}'.replace('.', ','), va='center', fontsize=8.5)
ax.set_yticks(range(len(rob)), [r[0] for r in rob]); ax.invert_yaxis(); ax.set_xlim(0, 65)
ax.set_xlabel('Écart médian de note (points sur 100)')
save(f, 'robustesse')
