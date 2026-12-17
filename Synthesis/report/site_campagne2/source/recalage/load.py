import json,glob,collections
m=json.load(open('qwen4-ptvreg-20261204/manifest.json'))
R={r['id']:r for r in m['rows']}
def base(r): return r['partition']=='exploratory' and r['window']=='gris_historique' and not r['tagged'] and not r['rubric'] and not r['center']
def fmt(r):
    if not base(r): return None
    if r['task']=='alignment' and r['layout']=='fusion' and r['mosaic']: return 'align-mos'
    if r['task']=='alignment' and r['layout']=='fusion' and len(r['files'])==16 and 'core' in r['blocks']: return 'align-16'
    if r['task']=='pairwise': return 'ab'
    if r['task']=='plausibility' and r['mosaic'] and r['blocks']==['core','grouping']: return 'plaus-mos'
    return None
ANS={}  # (model,mode,input) -> record
for f in sorted(glob.glob('benchmark-ptvreg-20261126/exploratory/*.jsonl'))+sorted(glob.glob('qwen4-ptvreg-20261204/rapport/*/exploratory/qwen4.jsonl')):
    for line in open(f):
        d=json.loads(line); r=R.get(d['input'])
        if not r or not fmt(r): continue
        k=(d['model'],d.get('effective_mode') or d.get('requested_mode'),d['input'])
        if k not in ANS: ANS[k]=d
