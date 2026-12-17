"""Chiffres et données des figures du rapport de synthèse, à partir des données du site."""
import json, glob, re, ast, sys
import numpy as np
from scipy.stats import spearmanr
SITE = sys.argv[1] if len(sys.argv) > 1 else '../site_campagne2/source'
I = json.load(open(f'{SITE}/index.json'))
P = {}
for f in sorted(glob.glob(f'{SITE}/data/c*.json')):
    P.update(json.load(open(f)))
def parse(x): return ast.literal_eval(x) if isinstance(x, str) else x
for k, v in P.items():
    v['g'] = parse(v['g']); v['j'] = parse(v['j'])
M = [m['id'] for m in I['models']]
test = [k for k, v in P.items() if v['s'] == 'test']
out = {}
def sc(v, key, g):
    a = v['j'].get(key)
    if not a or not a[g]: return None
    return a[g][0]
# 1. paires par écart (Gemma, retenue 0|0|0)
bands = [(0, 10), (10, 30), (30, 50), (50, 1e9)]
res = [[0, 0] for _ in bands]
for k in test:
    v = P[k]
    for a in range(5):
        for b in range(a + 1, 5):
            sa, sb = sc(v, '0|0|0', a), sc(v, '0|0|0', b)
            if sa is None or sb is None: continue
            ma, mb = v['g'][a][0], v['g'][b][0]
            gap = abs(ma - mb)
            i = next(i for i, (lo, hi) in enumerate(bands) if lo <= gap < hi)
            best, worst = (sa, sb) if ma < mb else (sb, sa)
            res[i][0] += 1 if best > worst else 0.5 if best == worst else 0
            res[i][1] += 1
out['bands'] = [[round(100 * x / n, 1), n] for x, n in res]
# 2. U-Net 100 : rho par juge
rho = {}
for mi, m in enumerate(M):
    xs, ys = [], []
    for k in test:
        s = sc(P[k], f'{mi}|0|0', 1)
        if s is not None: xs.append(s); ys.append(-P[k]['g'][1][0])
    r = spearmanr(xs, ys)
    rho[m] = [round(r.correlation, 3), round(r.pvalue, 3), len(xs)]
out['u100_rho'] = rho
out['u100_pts'] = [[P[k]['g'][1][0], sc(P[k], '0|0|0', 1), k] for k in sorted(test)]
# 3. U50 contre U100
better100 = sum(P[k]['g'][1][0] < P[k]['g'][0][0] for k in test)
pref = [0, 0, 0]; dmae = []; dsc = []
for k in test:
    s0, s1 = sc(P[k], '0|0|0', 0), sc(P[k], '0|0|0', 1)
    pref[0 if s1 > s0 else 1 if s1 == s0 else 2] += 1
    dmae.append(abs(P[k]['g'][1][0] - P[k]['g'][0][0])); dsc.append(abs(s1 - s0))
out['u50'] = dict(better100=better100, pref_100_egal_50=pref, dmae=round(float(np.mean(dmae)), 1), dsc_mean=round(float(np.mean(dsc)), 1), dsc_med=float(np.median(dsc)))
# 4. critique « homogène » et structures nommées (test, retenue)
pat = re.compile(r'homogen|uniform|featureless|smooth|lack of (internal )?(detail|differentiation)|lacks? (the )?(necessary )?(contrast|detail)', re.I)
hom = {}
for mi, m in enumerate(M):
    n = h = 0
    for k in test:
        a = P[k]['j'].get(f'{mi}|0|0')
        if not a: continue
        for x in a:
            if x and x[1]: n += 1; h += bool(pat.search(x[1]))
    hom[m] = [round(100 * h / n), n]
out['homogene'] = hom
S = {'crâne': r'skull|calvari|bone', 'ventricules': r'ventric', 'lésion, masse, cavité': r'lesion|mass|cavity|tumou?r|resection', 'substance grise et blanche': r'gr[ae]y.{0,15}white|white matter|gr[ae]y matter', 'sinus': r'sinus', 'mastoïdes': r'mastoid', 'sillons': r'sulc'}
txt = [x[1] for k in test for x in (P[k]['j'].get('0|0|0') or []) if x and x[1]]
out['structures'] = {s: round(100 * sum(bool(re.search(p, t, re.I)) for t in txt) / len(txt)) for s, p in S.items()}
out['n_txt'] = len(txt)
json.dump(out, open('chiffres.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'u100_pts'}, ensure_ascii=False, indent=1))
