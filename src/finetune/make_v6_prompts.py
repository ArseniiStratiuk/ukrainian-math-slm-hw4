"""v6 prompts. (1) N-ROUND Python generation for SFT targets: hint-guided ('nrh') and hint+gold rationalized ('nrr') PoT prompts,
same wording as tphint_pot / tprat_pot. nrh_tp/nrr_tp = train-part N-ROUND rows (train-part twin); nrh_v/nrr_v = val N-ROUND rows
(ONLY for the all-train model). Never used at inference. (2) valrest_mix = val rows not in valw_mix (to measure voting on all skills).
usage: make_v6_prompts.py"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import json
import pandas as pd

H = ROOT
tr = pd.read_csv(f"{H}/data/train.csv", dtype=str, keep_default_na=False).set_index("id")
val = set(pd.read_csv(f"{H}/data/val_ids.csv", dtype=str).id)
c = json.loads(open(f"{H}/prompts/tphint_pot.jsonl").readline())["messages"][0]["content"]
head = c[: c.index("Задача:")]
TAIL = "\n\nПравильна відповідь: {g}. Напиши програму, яка обчислює саме цю відповідь з чисел задачі (не записуй готову відповідь числом)."
nr = [i for i in tr.index if tr.loc[i].skill == "N-ROUND"]
for split, ids in (("tp", [i for i in nr if i not in val]), ("v", [i for i in nr if i in val])):
    for kind in ("nrh", "nrr"):
        with open(f"{H}/prompts/{kind}_{split}_pot.jsonl", "w") as f:
            for i in ids:
                r = tr.loc[i]
                hints = json.loads(r.hints)
                txt = (
                    head
                    + "Задача: "
                    + r.statement
                    + "\n\nПідказки:\n"
                    + "\n".join(f"{k+1}. {h}" for k, h in enumerate(hints))
                    + (TAIL.format(g=r.answer) if kind == "nrr" else "")
                )
                f.write(
                    json.dumps({"id": i, "messages": [{"role": "user", "content": txt}]}, ensure_ascii=False)
                    + "\n"
                )
    print(split, len(ids))
w = {json.loads(l)["id"] for l in open(f"{H}/prompts/valw_mix.jsonl")}
n = 0
with open(f"{H}/prompts/valrest_mix.jsonl", "w") as f:
    for l in open(f"{H}/prompts/val_mix.jsonl"):
        if json.loads(l)["id"] not in w:
            f.write(l)
            n += 1
print("valrest", n)
