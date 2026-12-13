"""Build an SFT file from self-generated outputs on the TRAIN PART only (rejection sampling: keep a sample only if its
answer, after the same extractor + canon() used for scoring, equals the gold answer of that train row).
usage: build_sft.py MODE PROMPTS.jsonl OUT_SFT.jsonl GEN1.jsonl [GEN2.jsonl ...]
MODE=cot : target = model text with everything after the last 'Відповідь:' replaced by the gold answer string.
MODE=pot : GEN files must be pot_exec outputs; target = the model text up to the end of its code block (no answer line;
           the answer comes from executing the code). Rows already in OUT are not duplicated; one target per row
           (shortest correct sample). Prints coverage.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402  (config also puts every src/ subfolder on sys.path)

import json
import sys
import re
import collections
from score import extract, canon
import pandas as pd

mode, pf, outf, *gens = sys.argv[1:]
tr = pd.read_csv(ROOT + "/data/train.csv", dtype=str, keep_default_na=False).set_index("id")
val = set(pd.read_csv(ROOT + "/data/val_ids.csv", dtype=str).id)
P = {json.loads(l)["id"]: json.loads(l) for l in open(pf)}
best = {}
for g in gens:
    for l in open(g):
        o = json.loads(l)
        i = o["id"]
        assert i not in val, "val row in SFT source!"
        if o.get("finish_reason") != "stop":
            continue
        gold = tr.loc[i].answer
        t = o["text"]
        if mode == "cot":
            p = extract(t)
            if p is None or canon(p) != gold:
                continue
            m = list(re.finditer("відповідь\\s*:", t, flags=re.I))[-1]
            tgt = t[: m.start()] + "Відповідь: " + gold
        else:
            a = o.get("pot", {}).get("ans")
            if a is None or canon(a) != gold:
                continue
            e = t.rfind("```")
            tgt = t[: e + 3].strip()
        if i not in best or len(tgt) < len(best[i]):
            best[i] = tgt
with open(outf, "w") as f:
    for i, tgt in best.items():
        f.write(
            json.dumps(
                {
                    "id": i,
                    "skill": tr.loc[i].skill,
                    "messages": P[i]["messages"] + [{"role": "assistant", "content": tgt}],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
miss = [i for i in P if i not in best]
print(
    f"{mode}: {len(best)}/{len(P)} rows have a correct sample; missing by skill:",
    dict(collections.Counter((tr.loc[i].skill for i in miss))),
)
json.dump(miss, open(outf + ".missing.json", "w"))
