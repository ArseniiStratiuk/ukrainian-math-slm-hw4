"""Cross-model pooled vote (rule fixed before scoring, no variants tuned on val).
Per row: candidates = canon(extract()) of every available answer from v3, v5, v6 (greedy + T0.7 samples).
Answer = plurality; ties -> v5 final answer (s6 on test / s6-twin = sft_v5__val_votedall on val) if among tied, else v5 greedy if tied, else first tied.
Sample sets mirror test on val: v3 and v6 samples exist only on the 6 weak skills on test, so on val the weak-skill sample files (valw) are used for them; v5 samples on all rows.
usage: pool_vote.py val|test"""
import json, sys, collections, csv
sys.path.insert(0,'/workspace/hw4/src')
from score import extract, canon
R='/workspace/hw4/runs/'
mode=sys.argv[1]
if mode=='val':
    files=[R+'sft_v3/out/sft_v3__mix.exec2.jsonl', R+'sft_v4sc/out/sft_v3__valw_mix.n4t0.7.exec2.jsonl',
           R+'sft_v5/out/sft_v5__mix.exec2.jsonl', R+'sc_v5wide/out/sft_v5__valall_mix.n4t0.7.exec2.jsonl',
           R+'sft_v6/out/sft_v6__mix.exec2.jsonl', R+'sft_v6/out/sft_v6__valw_mix.n4t0.7.exec2.jsonl']
    tb={}
    for l in open(R+'sc_v5wide/out/sft_v5__val_votedall.jsonl'):
        r=json.loads(l); tb[r['id']]=canon(extract(r['text'])) or None
    ids=[r['id'] for r in csv.DictReader(open('/workspace/hw4/data/val_ids.csv'))]
else:
    files=[R+'sft_v3/out/sft_v3all__test_mix.exec2.jsonl', R+'sft_v4sc/out/sft_v3all__testw_mix.n4t0.7.exec2.jsonl',
           R+'sft_v5/out/sft_v5all__test_mix.exec2.jsonl', R+'sc_v5widetest/out/sft_v5all__testall_mix.n4t0.7.exec2.jsonl',
           R+'sft_v6/out/sft_v6all__test_mix.exec2.jsonl', R+'sft_v6/out/sft_v6all__testw_mix.n4t0.7.exec2.jsonl']
    tb={r['id']:(canon(r['answer']) or None) for r in csv.DictReader(open('/workspace/hw4/submissions/s6_sft_v5all_scall_fb.csv'))}
    ids=[r['id'] for r in csv.DictReader(open('/workspace/hw4/data/sample_submission.csv'))]
C=collections.defaultdict(list); v5g={}
for k,fn in enumerate(files):
    for l in open(fn):
        r=json.loads(l); a=canon(extract(r['text'])) or None
        if a: C[r['id']].append(a)
        if k==2: v5g[r['id']]=a
out={}
for i in ids:
    c=collections.Counter(C[i])
    if not c: out[i]=tb.get(i); continue
    top=max(c.values()); best=[a for a,n in c.items() if n==top]
    if tb.get(i) in best: out[i]=tb[i]
    elif v5g.get(i) in best: out[i]=v5g[i]
    else: out[i]=best[0]
json.dump(out,open('/workspace/hw4/runs/pool_v3v5v6_'+mode+'.json','w'),ensure_ascii=False)
print(mode,'rows',len(ids),'with candidates',sum(1 for i in ids if C[i]),'avg cands',round(sum(len(C[i]) for i in ids)/len(ids),2),'differ from tiebreak/v5final',sum(1 for i in ids if out[i]!=tb.get(i)))
if mode=='val':
    import pandas as pd
    tr=pd.read_csv('/workspace/hw4/data/train.csv',dtype=str,keep_default_na=False).set_index('id')
    gold={i:canon(tr.loc[i,'answer']) for i in ids}
    sk={r['id']:r['skill'] for r in csv.DictReader(open('/workspace/hw4/data/val_ids.csv'))}
    p=sum(out[i]==gold[i] for i in ids); b=sum(tb[i]==gold[i] for i in ids)
    print('pooled',p,'/',len(ids),' s6-twin',b)
    for i in ids:
        if (out[i]==gold[i])!=(tb[i]==gold[i]): print(('FIXED ' if out[i]==gold[i] else 'BROKE '),i,sk[i],'gold',gold[i],'twin',tb[i],'pool',out[i],dict(collections.Counter(C[i])))
