"""v6 SFT data = v5 mix with ALL N-ROUND targets replaced by verified Python targets.
Why (found on train targets): v5 N-ROUND targets are chain-of-thought texts filtered only by the final answer; many are
'lucky-correct' with false steps (e.g. '8 менше п'яти', wrong digit/place), so the model learned inconsistent rounding steps.
New N-ROUND target = a self-generated program (base gemma: greedy, sampled, hint-guided or hint+gold rationalized) that
(a) gives the gold answer, (b) finished normally, (c) passes round_general.is_general (same code with the number replaced
gives correct half-up rounding on 15 fixed numbers). Up to K=2 distinct shortest programs per row. Rows without such a
program get no N-ROUND target. Val rows only with --allow_val (all-train model).
usage: make_mix_v6.py BASE_MIX OUT --mixprompts P --pot F1 [F2 ...] [--allow_val]"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import json
import sys
import re
import argparse
import collections
from round_general import is_general
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--mixprompts", required=True)
ap.add_argument("--pot", nargs="+")
ap.add_argument("--allow_val", action="store_true")
ap.add_argument("--k", type=int, default=2)
ap.add_argument(
    "--min_rows",
    type=int,
    default=10,
    help="fixed in advance: if fewer N-ROUND rows get a verified program, keep the v5 CoT targets that pass check_targets for the uncovered rows",
)
a = ap.parse_args()
from check_targets import bad_reason

tr = pd.read_csv((ROOT + "/data/train.csv"), dtype=str, keep_default_na=False).set_index("id")
val = set(pd.read_csv((ROOT + "/data/val_ids.csv"), dtype=str).id)
MP = {json.loads(l)["id"]: json.loads(l) for l in open(a.mixprompts)}
base = [json.loads(l) for l in open(a.base)]
keep = [o for o in base if o["skill"] != "N-ROUND"]
cand = collections.defaultdict(set)
for fn in a.pot:
    for l in open(fn):
        o = json.loads(l)
        i = o["id"]
        if i not in MP or tr.loc[i].skill != "N-ROUND":
            continue
        assert a.allow_val or i not in val
        if o.get("finish_reason") != "stop" or o.get("pot", {}).get("ans") != tr.loc[i].answer:
            continue
        t = o["text"]
        if re.search(r"правильн|підказ", t.lower()):
            continue
        e = t.rfind("```")
        tgt = t[: e + 3].strip()
        if is_general(tr.loc[i].statement, tgt):
            cand[i].add(tgt)
nr = [i for i in MP if tr.loc[i].skill == "N-ROUND"]
add = []
for i in nr:
    for tgt in sorted(cand[i], key=len)[: a.k]:
        add.append(
            {
                "id": i,
                "skill": "N-ROUND",
                "method": "pot",
                "messages": MP[i]["messages"] + [{"role": "assistant", "content": tgt}],
            }
        )
with open(a.out, "w") as f:
    for o in keep + add:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
miss = [i for i in nr if not cand[i]]
fb = []
if len(nr) - len(miss) < a.min_rows:
    fb = [
        o
        for o in base
        if o["skill"] == "N-ROUND"
        and o["id"] in set(miss)
        and o["method"] == "cot"
        and not bad_reason("N-ROUND", tr.loc[o["id"]].statement, o["messages"][-1]["content"])
    ]
    add += fb
json.dump(
    {
        "base": a.base,
        "n_base": len(base),
        "n_base_nround": len(base) - len(keep),
        "n_out": len(keep) + len(add),
        "nround_rows": len(nr),
        "nround_rows_with_target": len(nr) - len(miss),
        "nround_examples": len(add),
        "cot_fallback_examples": len(fb),
        "nround_missing": miss,
    },
    open(a.out + ".meta.json", "w"),
    indent=0,
)
print("cot fallback", len(fb))
print(
    a.out,
    "base",
    len(base),
    "N-ROUND old",
    len(base) - len(keep),
    "new",
    len(add),
    "rows covered",
    len(nr) - len(miss),
    "/",
    len(nr),
)
