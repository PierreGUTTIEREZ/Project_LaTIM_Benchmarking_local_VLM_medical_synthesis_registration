import json, itertools, os, collections
from PIL import Image
exec(open('load.py').read())
IMG = '../rimg/recalage_images/'
OUT = '../site2/recexp/'
V = ['20_10_5', '25_14_6', '30_18_8', '40_25_12', '60_40_20']
MODELS = [('qwen4', 'Qwen 4 (35B-A3B)', ['off', 'low', 'high', 'xhigh'], 'high'),
          ('muse', 'Muse Glimmer', ['low', 'medium', 'high', 'xhigh'], 'medium'),
          ('gemma', 'Gemma 4 31B', ['off', 'on'], 'on'),
          ('minicpm', 'MiniCPM-V', ['off', 'on'], 'on'),
          ('tencent', 'Tencent WeMM', ['off', 'on'], 'on'),
          ('qwen', 'Qwen 3.8', ['off', 'low', 'medium', 'xhigh'], 'low'),
          ('nemotron', 'Nemotron 3', ['off', 'on'], 'off')]
rows = collections.defaultdict(dict)  # (case, plane) -> fmt -> list
for r in R.values():
    f = fmt(r)
    if f: rows[(r['case'], r['orientation'])].setdefault(f, []).append(r)
groups = sorted(rows)
def clean(d):
    a = d.get('answer') if isinstance(d.get('answer'), dict) else None
    if not a or d.get('status') not in (None, 'ok'):
        return [None, 'Réponse invalide (' + str(d.get('status')) + ').', None]
    s = a.get('score'); c = a.get('choice'); df = a.get('defect')
    return [s if s is not None else c, (a.get('reason') or '').strip(), df]
G = []; A = {}
def put(key, inp):
    for mid, _, modes, _ in MODELS:
        for mo in modes:
            d = ANS.get((mid, mo, inp))
            if d: A[f'{key}|{mid}|{mo}'] = clean(d)
for gi, (case, plane) in enumerate(groups):
    fm = rows[(case, plane)]
    byv = lambda f: {r['variant']: r for r in fm[f]}
    am, a16, pm = byv('align-mos'), byv('align-16'), byv('plaus-mos')
    cands = []
    for vi, v in enumerate(V):
        ref = pm[v]['reference'][0]
        cands.append({'v': v, 'tre': round(am[v]['reference'][0]['tre'], 2),
                      'jneg': ref['j_negative'], 'hit': [pm[v]['indices'].index(h) for h in ref['hit_indices'] if h in pm[v]['indices']],
                      'idx': pm[v]['indices']})
        put(f'm|{gi}|{vi}', am[v]['id']); put(f's|{gi}|{vi}', a16[v]['id']); put(f'p|{gi}|{vi}', pm[v]['id'])
    abl = []
    order = sorted(fm['ab'], key=lambda r: (r['variant'][0] == r['variant'][1], -abs(r['reference'][0]['tre'] - r['reference'][1]['tre']), r['variant'][0]))
    for ti, r in enumerate(order):
        abl.append({'a': r['variant'][0], 'b': r['variant'][1], 'ta': round(r['reference'][0]['tre'], 2), 'tb': round(r['reference'][1]['tre'], 2)})
        put(f'a|{gi}|{ti}', r['id'])
    G.append({'case': case, 'plane': plane, 'c': cands, 'ab': abl, 'idx16': a16[V[0]]['indices']})
    # sprites
    im = Image.new('RGB', (1152, 384 * 5))
    for vi, v in enumerate(V): im.paste(Image.open(IMG + am[v]['files'][0]['sha256'][:16] + '.webp').resize((1152, 384)), (0, 384 * vi))
    im.save(f'{OUT}m{gi:02d}.webp', quality=74)
    im = Image.new('RGB', (1152, 384 * 5))
    for vi, v in enumerate(V): im.paste(Image.open(IMG + pm[v]['files'][0]['sha256'][:16] + '.webp').resize((1152, 384)), (0, 384 * vi))
    im.save(f'{OUT}p{gi:02d}.webp', quality=74)
    T = 256; im = Image.new('RGB', (T * 4 * 5, T * 4))
    for vi, v in enumerate(V):
        for k, x in enumerate(a16[v]['files']):
            im.paste(Image.open(IMG + x['sha256'][:16] + '.webp').resize((T, T)), (vi * 4 * T + (k % 4) * T, (k // 4) * T))
    im.save(f'{OUT}s{gi:02d}.webp', quality=72)
    W, H = 384, 192; im = Image.new('RGB', (W * 16, H * len(order)))
    for ti, r in enumerate(order):
        for k, x in enumerate(r['files']):
            im.paste(Image.open(IMG + x['sha256'][:16] + '.webp').resize((W, H)), (k * W, ti * H))
    im.save(f'{OUT}a{gi:02d}.webp', quality=72)
prompts = {}
for f, key in (('align-mos', 'm'), ('align-16', 's'), ('ab', 'a'), ('plaus-mos', 'p')):
    prompts[key] = next(r['prompt'] for r in R.values() if fmt(r) == f)
D = {'models': [{'id': m, 'name': n, 'modes': mo, 'def': d} for m, n, mo, d in MODELS], 'groups': G, 'ans': A, 'prompts': prompts, 'V': V}
s = json.dumps(D, ensure_ascii=False, separators=(',', ':'))
open(OUT + 'data.json', 'w').write(s)
open(OUT + 'data.js', 'w').write('window.RECX=' + s + ';')
print(len(G), len(A), len(s) // 1024, 'KB')
