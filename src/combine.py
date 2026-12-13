"""Combine per-skill accuracy of all scored runs into runs/per_skill_all.{csv,md} (rows: skill, cols: run_id)."""
import pandas as pd, glob, os
R={}
for f in sorted(glob.glob('/workspace/hw4/runs/*/predictions_scored.csv')):
    d=pd.read_csv(f,dtype=str,keep_default_na=False); d['c']=d.correct=='True'
    R[os.path.basename(os.path.dirname(f))]=d.groupby('skill').c.mean()
    n=d.groupby('skill').size()
t=pd.DataFrame(R); t.insert(0,'n',n); t=t.sort_values(t.columns[-1])
tot=pd.DataFrame({k:[v] for k,v in {r:pd.read_csv(f'/workspace/hw4/runs/{r}/predictions_scored.csv',dtype=str).correct.eq('True').mean() for r in R}.items()},index=['ALL']); tot.insert(0,'n',int(n.sum()))
t=pd.concat([t,tot]).round(3); t.to_csv('/workspace/hw4/runs/per_skill_all.csv',index_label='skill')
open('/workspace/hw4/runs/per_skill_all.md','w').write(t.to_markdown()); print(t.to_string())
