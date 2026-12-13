"""Per-skill routed submission: for skills in ROUTE_JSON use the CoT output, else the PoT (executed) output; if the chosen
output has no answer, use the other method's output when available. Same extractor + canon() as val scoring.
usage: route_submit.py ROUTE_JSON POT_EXEC.jsonl OUT.csv COT1.jsonl [COT2.jsonl ...]"""
import json, sys, csv
sys.path.insert(0,'/workspace/hw4/src')
from score import extract, canon
import pandas as pd
rj,potf,outf,*cotfs=sys.argv[1:]
R=set(json.load(open(rj)))
def load(fs):
    O={}
    for f in fs:
        for l in open(f): o=json.loads(l); O[o['id']]=canon(extract(o['text'])) or None
    return O
P_=load([potf]); C=load(cotfs)
t=pd.read_csv('/workspace/hw4/data/test.csv',dtype=str).set_index('id')
ss=pd.read_csv('/workspace/hw4/data/sample_submission.csv',dtype=str,keep_default_na=False)
ans=[]; st={'cot':0,'pot':0,'fb':0,'zero':0}
for i in ss.id:
    a,b=(C.get(i),P_.get(i)) if t.skill[i] in R else (P_.get(i),C.get(i))
    if a: st['cot' if t.skill[i] in R else 'pot']+=1; ans.append(a)
    elif b: st['fb']+=1; ans.append(b)
    else: st['zero']+=1; ans.append('0')
out=pd.DataFrame({'id':ss.id,'answer':ans})
assert len(out)==3561 and list(out.id)==list(ss.id) and list(out.columns)==list(ss.columns)
out.to_csv(outf,index=False,quoting=csv.QUOTE_MINIMAL); print(outf,st)
