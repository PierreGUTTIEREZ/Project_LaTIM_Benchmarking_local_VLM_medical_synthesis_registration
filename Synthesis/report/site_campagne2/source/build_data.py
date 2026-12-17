"""Données du site : réponses des VLM, métriques et images, rangées par patient.

Écrit data/cNN.json (et data/cNN.js pour une ouverture locale sans serveur) et source/index.json
(petit, inséré dans la page par assemble.py). À lancer depuis Synthesis/pipeline :

    uv run python ../report/site_campagne2/source/build_data.py
"""
import json, sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # report/site_campagne2/source
U = HERE.parents[2]                             # Synthesis/
sys.path.insert(0, str(U / 'pipeline'))
import config  # noqa: E402

TB = U / 'sct_generation/work/testbench_v2'
OUT = HERE.parent
(OUT / 'data').mkdir(exist_ok=True)

MODELS = [
    ('gemma4:31b', 'Gemma 4 31B', 'Google'),
    ('qwen3.8:27b', 'Qwen 3.8 27B', 'Alibaba'),
    ('qwen3.6:35b-a3b', 'Qwen 3.6 35B-A3B', 'Alibaba'),
    ('nemotron3:33b', 'Nemotron 3 Nano Omni', 'NVIDIA'),
    ('qwen3-vl:32b', 'Qwen3-VL 32B', 'Alibaba'),
    ('qwen3-vl:30b', 'Qwen3-VL 30B-A3B', 'Alibaba'),
    ('medgemma:27b', 'MedGemma 27B', 'Google, médical'),
]
PROMPTS = [
    ('mri_consistency_v1', 'Cohérence avec l’IRM', 'Vérifier, coupe par coupe, que chaque structure du CT est là où l’IRM la montre.'),
    ('checklist_v1', 'Région par région', 'Passer en revue crâne, cerveau, ventricules, sinus, tissus mous, artefacts.'),
    ('quality_v1', 'Qualité globale', 'Juger la qualité générale, défauts subtils compris, comme un radiologue.'),
]
DISPLAYS = [
    ('large', 'Large', 'Fenêtre −1000 à +1000 HU', ['large']),
    ('cerveau', 'Cerveau', 'Fenêtre 0 à 80 HU', ['cerveau']),
    ('3canaux', '3 canaux', 'Trois fenêtres dans les trois couleurs', ['3canaux']),
    ('cerveau_os', 'Cerveau + os', 'Fenêtre cerveau puis fenêtre os (9 images)', ['cerveau', 'os']),
]
GENS = [
    ('unet_cv/epoch_050', 'U-Net 50 époques', 'unet'),
    ('unet_cv/epoch_100', 'U-Net 100 époques', 'unet'),
    ('fedsynth/li', 'Li', 'fed'),
    ('fedsynth/fu', 'Fu', 'fed'),
    ('fedsynth/spadea', 'Spadea', 'fed'),
]
MI = {m[0]: i for i, m in enumerate(MODELS)}
PI = {p[0]: i for i, p in enumerate(PROMPTS)}
DI = {d[0]: i for i, d in enumerate(DISPLAYS)}
GI = {g[0]: i for i, g in enumerate(GENS)}

# --- banc d'essai
frames = [pd.read_csv(TB / s / d[0] / 'testbench.csv') for s in ('val', 'test') for d in DISPLAYS]
tb = pd.concat(frames, ignore_index=True)
labels = {d[0]: tb[tb.display == d[0]].image_labels.iloc[0].split('|') for d in DISPLAYS}
items = tb.set_index('item_id')[['patient_id', 'generator', 'display']]
vol = tb.drop_duplicates(['patient_id', 'generator']).set_index(['patient_id', 'generator'])
dose = pd.concat([pd.read_csv(TB / s / 'dose_metrics.csv') for s in ('val', 'test')])
dose = dose.drop_duplicates(['patient_id', 'generator', 'modality'], keep='last').set_index(['patient_id', 'generator', 'modality'])

# --- jugements
j = pd.read_csv(U / 'results/v2/judgements.csv', dtype={'error': str, 'assessment': str})
j = j[j.error.isna() & j.assessment.notna() & j.model.isin(MI)]
j = j.drop_duplicates(['model', 'prompt_name', 'item_id'], keep='last')
j = j.join(items, on='item_id', rsuffix='_tb')
print(len(j), 'jugements')

patients = tb.drop_duplicates('patient_id').sort_values('patient_id')
pids = list(patients.patient_id)
CH = 6
chunk_of = {p: i // CH for i, p in enumerate(pids)}

def r(x, n=1):
    return None if pd.isna(x) else round(float(x), n)

recs = {}
for row in patients.itertuples():
    p = row.patient_id
    g = []
    for gid, _, _ in GENS:
        v = vol.loc[(p, gid)]
        def dz(mod):
            try:
                return r(dose.loc[(p, gid, mod)].gamma, 1)
            except KeyError:
                return None
        g.append([r(v.mae_hu_slice), r(v.mae_hu), r(v.ssim_slice, 3), dz('photons'), dz('protons')])
    recs[p] = {'c': row.center, 's': row.split, 'p1': int(row.phase1), 'f': int(row.fold),
               'z': [int(z) for z in row.slice_indices.split('+')], 'g': g, 'j': {}}

for (m, pr, d, p), grp in j.groupby(['model', 'prompt_name', 'display', 'patient_id']):
    arr = [None] * 5
    for x in grp.itertuples():
        arr[GI[x.generator]] = [int(x.score), ' '.join(str(x.assessment).split())]
    recs[p]['j'][f'{MI[m]}|{PI[pr]}|{DI[d]}'] = arr

sizes = []
for c in range(max(chunk_of.values()) + 1):
    data = {p: recs[p] for p in pids if chunk_of[p] == c}
    txt = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    (OUT / 'data' / f'c{c:02d}.json').write_text(txt, encoding='utf-8')
    (OUT / 'data' / f'c{c:02d}.js').write_text(f'window.__siteChunk({c},{txt});', encoding='utf-8')
    sizes.append(len(txt.encode()))
print('chunks', len(sizes), 'total MB', round(sum(sizes) / 1e6, 1), 'max KB', max(sizes) // 1024)

# --- résumé
A = U / 'results/v2/analysis'
lt = pd.read_csv(A / 'test/leaderboard.csv')
base = lt[lt.model.str.startswith('(r')].iloc[0]
models_out = []
for mid, name, org in MODELS:
    x = lt[lt.model == mid].iloc[0]
    models_out.append({'id': mid, 'name': name, 'org': org,
                       'pairs': r(x.pair_accuracy, 3), 'pairs_lo': r(x.pair_accuracy_ci_low, 3), 'pairs_hi': r(x.pair_accuracy_ci_high, 3),
                       'rho': r(x.spearman_intra, 3), 'rho_lo': r(x.spearman_intra_ci_low, 3), 'rho_hi': r(x.spearman_intra_ci_high, 3),
                       'glob': r(x.spearman_global, 3), 'auroc': r(x.auroc, 3), 'mean': r(x.score_mean, 0), 'std': r(x.score_std, 0)})
bc = pd.read_csv(A / 'test/by_center.csv').set_index('model')
centers = {m[0]: [r(bc.loc[m[0], k], 2) for k in ('centre A', 'centre B', 'centre C', 'sans C')] for m in MODELS}

st = pd.read_csv(A / 'test/scores_and_metrics.csv')
g4 = st[st.model == 'gemma4:31b']
scatter = [[x.patient_id, GI[x.generator], round(x.mae_hu_slice, 1), int(x.score)] for x in g4.itertuples()]

def fam(gid):
    return 'unet' if 'unet' in gid else 'fed'
pairs = {'cross': [0, 0], 'unet': [0, 0], 'fed': [0, 0]}
for p, d in g4.groupby('patient_id'):
    rows = d.to_dict('records')
    for a, b in itertools.combinations(rows, 2):
        k = 'cross' if fam(a['generator']) != fam(b['generator']) else fam(a['generator'])
        best, worst = (a, b) if a['mae_hu_slice'] < b['mae_hu_slice'] else (b, a)
        pairs[k][0] += 1 if best['score'] > worst['score'] else 0.5 if best['score'] == worst['score'] else 0
        pairs[k][1] += 1
pairs = {k: [round(v[0] / v[1], 3), v[1]] for k, v in pairs.items()}
gen_test = pd.read_csv(A / 'test/generators.csv').set_index('generator')
gens_out = [{'id': gid, 'name': n, 'fam': f, 'mae_s': r(gen_test.loc[gid, 'mae_hu_slice_mean']), 'mae_v': r(gen_test.loc[gid, 'mae_hu_mean'])} for gid, n, f in GENS]

def full_prompt(display, prompt):
    lab = labels[display]
    head = f"You are given {len(lab)} images of the same patient's head, in this order:\n" + '\n'.join(f'Image {i}: {l}.' for i, l in enumerate(lab, 1))
    return head + '\n\n' + config.PROMPTS[prompt]

p2 = pd.read_csv(A / 'phase2/leaderboard.csv')
p1 = pd.read_csv(A / 'phase1/leaderboard.csv')
sel1 = json.loads((A / 'phase1/selection.json').read_text())
choice = {
    'displays_gemma': {d: r(p1[(p1.model == 'gemma4:31b') & (p1.display == d)].spearman_intra.iloc[0], 2) for d, *_ in DISPLAYS},
    'displays_mean': {d: round(v, 2) for d, v in sel1['by_display'].items()},
    'prompts_gemma': {p: r(p2[(p2.model == 'gemma4:31b') & (p2.prompt_name == p)].spearman_intra.iloc[0], 2) for p, *_ in PROMPTS},
}
index = {
    'models': models_out, 'prompts': [{'id': p, 'name': n, 'desc': d} for p, n, d in PROMPTS],
    'prompt_text': {f'{PI[p]}|{DI[d]}': full_prompt(d, p) for p, *_ in PROMPTS for d, *_ in DISPLAYS},
    'displays': [{'id': d, 'name': n, 'desc': ds, 'views': v, 'labels': labels[d]} for d, n, ds, v in DISPLAYS],
    'gens': gens_out,
    'patients': [[p, recs[p]['c'], recs[p]['s'], recs[p]['p1'], chunk_of[p]] for p in pids],
    'baseline': {'pairs': r(base.pair_accuracy, 3), 'rho': r(base.spearman_intra, 3), 'rho_lo': r(base.spearman_intra_ci_low, 3), 'rho_hi': r(base.spearman_intra_ci_high, 3)},
    'centers': centers, 'scatter': scatter, 'pairs': pairs, 'choice': choice,
    'n_judgements': int(len(j)),
}
(HERE / 'index.json').write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
print('index KB', len(json.dumps(index, ensure_ascii=False)) // 1024)
print(pairs)
