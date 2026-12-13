"""Row-level candidate stacker (HistGradientBoosting) on the s7 pool. usage: stack.py  (CV on val; if OOF>=453 trains on val + predicts test -> runs/stack_test.json)"""
import json, sys, collections, csv, re
import numpy as np, pandas as pd
sys.path.insert(0,'/workspace/hw4/src')
from score import extract, canon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
R='/workspace/hw4/runs/'; D='/workspace/hw4/data/'
FILES={'val':[R+'sft_v3/out/sft_v3__mix.exec2.jsonl', R+'sft_v4sc/out/sft_v3__valw_mix.n4t0.7.exec2.jsonl',
           R+'sft_v5/out/sft_v5__mix.exec2.jsonl', R+'sc_v5wide/out/sft_v5__valall_mix.n4t0.7.exec2.jsonl',
           R+'sft_v6/out/sft_v6__mix.exec2.jsonl', R+'sft_v6/out/sft_v6__valw_mix.n4t0.7.exec2.jsonl'],
 'test':[R+'sft_v3/out/sft_v3all__test_mix.exec2.jsonl', R+'sft_v4sc/out/sft_v3all__testw_mix.n4t0.7.exec2.jsonl',
           R+'sft_v5/out/sft_v5all__test_mix.exec2.jsonl', R+'sc_v5widetest/out/sft_v5all__testall_mix.n4t0.7.exec2.jsonl',
           R+'sft_v6/out/sft_v6all__test_mix.exec2.jsonl', R+'sft_v6/out/sft_v6all__testw_mix.n4t0.7.exec2.jsonl']}
def load(mode):
    files=FILES[mode]
    if mode=='val':
        ids=[r['id'] for r in csv.DictReader(open(D+'val_ids.csv'))]
        sk={r['id']:r['skill'] for r in csv.DictReader(open(D+'val_ids.csv'))}
        s6={}
        for l in open(R+'sc_v5wide/out/sft_v5__val_votedall.jsonl'):
            r=json.loads(l); s6[r['id']]=canon(extract(r['text'])) or None
    else:
        ids=[r['id'] for r in csv.DictReader(open(D+'sample_submission.csv'))]
        sk={r['id']:r['skill'] for r in csv.DictReader(open(D+'test.csv'))}
        s6={r['id']:(canon(r['answer']) or None) for r in csv.DictReader(open('/workspace/hw4/submissions/s6_sft_v5all_scall_fb.csv'))}
    V=collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(3)))  # id->ans->votes per model
    P=collections.defaultdict(lambda: collections.defaultdict(float))   # PoT votes
    G=collections.defaultdict(dict)  # id->model->greedy ans
    for k,fn in enumerate(files):
        m=k//2
        for l in open(fn):
            r=json.loads(l); a=canon(extract(r['text'])) or None
            if not a: continue
            V[r['id']][a][m]+=1
            if r['text'].lstrip().startswith('```python') or 'pot' in r: P[r['id']][a]+=1
            if k%2==0: G[r['id']][m]=a
    return ids,sk,s6,V,P,G
def typ(a): return 2 if '/' in a else (1 if '.' in a else 0)
def build(mode, gold=None):
    ids,sk,s6,V,P,G=load(mode)
    skills=sorted(set(sk.values()))
    rows=[]
    for i in ids:
        c=V[i]
        if not c: continue
        tot={a:v.sum() for a,v in c.items()}; N=sum(tot.values()); srt=sorted(tot.values(),reverse=True)
        for a,v in c.items():
            t=tot[a]; rank=1+sum(1 for x in tot.values() if x>t)
            nxt=max([x for b,x in tot.items() if b!=a],default=0)
            f=[v[0],v[1],v[2],t,t/N,int(G[i].get(0)==a),int(G[i].get(1)==a),int(G[i].get(2)==a),int(s6.get(i)==a),rank,t-nxt,len(c),skills.index(sk[i]) if sk[i] in skills else -1,typ(a),P[i][a]/t,len(a)]
            rows.append((i,a,f,int(gold is not None and a==gold[i])))
    return ids,rows,s6
def main():
    import pandas as pd
    tr=pd.read_csv(D+'train.csv',dtype=str,keep_default_na=False).set_index('id')
    vids=[r['id'] for r in csv.DictReader(open(D+'val_ids.csv'))]
    gold={i:canon(tr.loc[i,'answer']) for i in vids}
    ids,rows,s6=build('val',gold)
    X=np.array([r[2] for r in rows],float); y=np.array([r[3] for r in rows]); rid=np.array([r[0] for r in rows])
    mk=lambda: HistGradientBoostingClassifier(max_depth=3,max_iter=100,learning_rate=0.1,min_samples_leaf=10,random_state=0)
    pred={}
    for trn,tst in KFold(5,shuffle=True,random_state=0).split(ids):
        trs=set(ids[j] for j in trn); tm=np.array([x in trs for x in rid])
        m=mk().fit(X[tm],y[tm]); p=m.predict_proba(X[~tm])[:,1]
        idx=np.where(~tm)[0]
        for i in set(rid[idx]):
            ii=[k for k,j in enumerate(idx) if rid[j]==i]
            pred[i]=rows[idx[ii[int(np.argmax(p[ii]))]]][1]
    oof=sum(pred.get(i)==gold[i] for i in ids); oracle=len(set(rid[y==1]))
    pool=json.load(open(R+'pool_v3v5v6_val.json')); pv=sum(pool[i]==gold[i] for i in ids)
    print('OOF',oof,'/',len(ids),'pool vote',pv,'oracle (gold among candidates)',oracle)
    json.dump(pred,open(R+'stack_oof_val.json','w'),ensure_ascii=False)
    if oof<453 and not __import__("os").environ.get("FORCE"): print('below 453 -> no test build'); return
    m=mk().fit(X,y)
    tids,trows,_=build('test')
    Xt=np.array([r[2] for r in trows],float); p=m.predict_proba(Xt)[:,1]
    best={}
    for r,pp in zip(trows,p):
        if r[0] not in best or pp>best[r[0]][0]: best[r[0]]=(pp,r[1])
    json.dump({i:b[1] for i,b in best.items()},open(R+'stack_test.json','w'),ensure_ascii=False)
    print('test rows',len(best))
main()
