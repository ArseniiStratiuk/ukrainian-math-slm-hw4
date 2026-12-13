"""s7 pool + untrained base gemma-3-4b-it voters (1 vote each). Rule fixed before scoring: plurality, ties -> s7 answer.
Variant A: + base PoT (x2 executor). Variant B: A + base CoT (cot_ref), restricted to rows where test has CoT outputs: on test = test_cotr (route-v1 CoT skills) + test_cotfb (PoT-empty rows); mirrored on val = cot_ref on route-v1 CoT skills + rows with empty base PoT (note: route v1 skill list was chosen on val).
usage: pool_base.py val|test A|B"""
import json, sys, collections, csv
sys.path.insert(0,'/workspace/hw4/src')
from score import extract, canon
R='/workspace/hw4/runs/'; O='/workspace/hw4/outputs/'; D='/workspace/hw4/data/'
mode,var=sys.argv[1:3]
if mode=='val':
    files=[R+'sft_v3/out/sft_v3__mix.exec2.jsonl', R+'sft_v4sc/out/sft_v3__valw_mix.n4t0.7.exec2.jsonl',
           R+'sft_v5/out/sft_v5__mix.exec2.jsonl', R+'sc_v5wide/out/sft_v5__valall_mix.n4t0.7.exec2.jsonl',
           R+'sft_v6/out/sft_v6__mix.exec2.jsonl', R+'sft_v6/out/sft_v6__valw_mix.n4t0.7.exec2.jsonl']
    ids=[r['id'] for r in csv.DictReader(open(D+'val_ids.csv'))]; sk={r['id']:r['skill'] for r in csv.DictReader(open(D+'val_ids.csv'))}
    s7=json.load(open(R+'pool_v3v5v6_val.json')); potf=O+'gemma-3-4b-it__pot.exec2.jsonl'
else:
    files=[R+'sft_v3/out/sft_v3all__test_mix.exec2.jsonl', R+'sft_v4sc/out/sft_v3all__testw_mix.n4t0.7.exec2.jsonl',
           R+'sft_v5/out/sft_v5all__test_mix.exec2.jsonl', R+'sc_v5widetest/out/sft_v5all__testall_mix.n4t0.7.exec2.jsonl',
           R+'sft_v6/out/sft_v6all__test_mix.exec2.jsonl', R+'sft_v6/out/sft_v6all__testw_mix.n4t0.7.exec2.jsonl']
    ids=[r['id'] for r in csv.DictReader(open(D+'sample_submission.csv'))]; sk={r['id']:r['skill'] for r in csv.DictReader(open(D+'test.csv'))}
    s7={r['id']:(canon(r['answer']) or None) for r in csv.DictReader(open('/workspace/hw4/submissions/s7_pool_v3v5v6.csv'))}
    potf=O+'gemma-3-4b-it__test_pot.exec2.jsonl'
C=collections.defaultdict(list)
def add(fn,keep=None):
    out={}
    for l in open(fn):
        r=json.loads(l)
        if keep is not None and r['id'] not in keep: continue
        a=canon(extract(r['text'])) or None; out[r['id']]=a
        if a: C[r['id']].append(a)
    return out
for fn in files: add(fn)
pot=add(potf)
if var=='B':
    if mode=='test': add(O+'gemma-3-4b-it__test_cotr.jsonl'); add(O+'gemma-3-4b-it__test_cotfb.jsonl')
    else:
        cs=set(json.load(open(R+'route_v1_cot_skills.json'))) if False else None
        import glob
        cs=None
        for p in glob.glob(R+'route_v1*.json'):
            try: cs=set(json.load(open(p))); break
            except Exception: pass
        if cs is None: cs={'EQ-MUL','F-MIXED','G-VOL','N-DIVREM','N-DIVTEST','N-POWER','N-ROUND','U-MASS'}
        keep={i for i in ids if sk[i] in cs or not pot.get(i)}
        add(O+'gemma-3-4b-it__cot_ref.jsonl',keep)
out={}
for i in ids:
    c=collections.Counter(C[i])
    if not c: out[i]=s7.get(i); continue
    top=max(c.values()); best=[a for a,n in c.items() if n==top]
    out[i]=s7[i] if s7.get(i) in best else best[0]
json.dump(out,open(R+'pool_base_'+var+'_'+mode+'.json','w'),ensure_ascii=False)
print(mode,var,'differ from s7',sum(1 for i in ids if out[i]!=s7.get(i)))
if mode=='val':
    import pandas as pd
    tr=pd.read_csv(D+'train.csv',dtype=str,keep_default_na=False).set_index('id')
    g={i:canon(tr.loc[i,'answer']) for i in ids}
    print('score',sum(out[i]==g[i] for i in ids),'/',len(ids),'s7',sum(s7[i]==g[i] for i in ids))
    for i in ids:
        if (out[i]==g[i])!=(s7[i]==g[i]): print('FIXED' if out[i]==g[i] else 'BROKE',i,sk[i],g[i],s7[i],out[i])
