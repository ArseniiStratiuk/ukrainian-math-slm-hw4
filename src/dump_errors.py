"""Dump up to N wrong predictions of a run (fixed seed sample) for manual categorisation.
usage: dump_errors.py RUN_ID OUTPUTS.jsonl N  -> /workspace/hw4/runs/RUN_ID/errors_sample.md"""
import pandas as pd, json, sys
run,of,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
tr=pd.read_csv('/workspace/hw4/data/train.csv',dtype=str,keep_default_na=False).set_index('id')
O={json.loads(l)['id']:json.loads(l) for l in open(of)}
d=pd.read_csv(f'/workspace/hw4/runs/{run}/predictions_scored.csv',dtype=str,keep_default_na=False)
w=d[d.correct=='False']; w=w.sample(min(n,len(w)),random_state=0).sort_values('skill')
with open(f'/workspace/hw4/runs/{run}/errors_sample.md','w') as f:
    f.write(f'# {run}: {len(w)} of {int((d.correct=="False").sum())} wrong predictions (sample random_state=0)\n\n')
    for k,r in enumerate(w.itertuples()):
        f.write(f"## {k+1}. {r.id} {r.skill} gold={r.gold} pred={r.pred} finish={O[r.id]['finish_reason']}\n"
                f"Q: {tr.loc[r.id].statement}\n```\n{O[r.id]['text'][-700:]}\n```\n\n")
print(len(w),'->',f'/workspace/hw4/runs/{run}/errors_sample.md')
