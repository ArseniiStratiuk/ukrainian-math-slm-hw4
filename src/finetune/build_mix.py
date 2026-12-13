"""Mixed SFT data (code or chain of thought) from self-generated TRAIN-PART samples, rejection-filtered against gold.
Per skill, the method (pot = Python code, cot = reasoning text) is the one with the higher success rate on the TRAIN PART
(tie -> pot). Each row gets: a correct sample of the skill's method if any, else a correct sample of the other method,
else nothing (listed as missing). User turn = the short 'mix' prompt; target ends with the code block (pot) or with
'Відповідь: <gold>' (cot). Val rows are asserted absent.
usage: build_mix.py OUT.jsonl --pot P1.exec.jsonl [P2 ...] --cot C1.jsonl [C2 ...] [--mixprompts prompts/trainpart_mix.jsonl]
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
import argparse
from score import extract, canon
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--pot", nargs="*", default=[])
ap.add_argument("--cot", nargs="*", default=[])
ap.add_argument("--hintpot", nargs="*", default=[])
ap.add_argument("--ratpot", nargs="*", default=[])
ap.add_argument("--ratcot", nargs="*", default=[])
ap.add_argument(
    "--rat_k",
    type=int,
    default=3,
    help="v5: up to k distinct correct rationalized samples per row that has no other correct sample",
)
ap.add_argument("--hintcot", nargs="*", default=[])
ap.add_argument("--allow_val", action="store_true", help="final all-train model only")
ap.add_argument(
    "--choice",
    default=None,
    help="meta.json whose per-skill choice to reuse (e.g. chosen from greedy runs only)",
)
ap.add_argument("--mixprompts", default=ROOT + "/prompts/trainpart_mix.jsonl")
a = ap.parse_args()
tr = pd.read_csv(ROOT + "/data/train.csv", dtype=str, keep_default_na=False).set_index("id")
val = set(pd.read_csv(ROOT + "/data/val_ids.csv", dtype=str).id)
MP = {json.loads(l)["id"]: json.loads(l) for l in open(a.mixprompts)}
ok = {"pot": collections.defaultdict(list), "cot": collections.defaultdict(list)}
okh = {"pot": collections.defaultdict(list), "cot": collections.defaultdict(list)}
okr = {"pot": collections.defaultdict(list), "cot": collections.defaultdict(list)}
tried = {"pot": collections.Counter(), "cot": collections.Counter()}
for meth, files, hint in (
    ("pot", a.pot, 0),
    ("cot", a.cot, 0),
    ("pot", a.hintpot, 1),
    ("cot", a.hintcot, 1),
    ("pot", a.ratpot, 2),
    ("cot", a.ratcot, 2),
):
    for fn in files:
        for l in open(fn):
            o = json.loads(l)
            i = o["id"]
            assert a.allow_val or i not in val
            gold = tr.loc[i].answer
            t = o["text"]
            if not hint:
                tried[meth][i] += 1
            elif "підказ" in t.lower():
                continue
            if hint == 2 and re.search("правильн|дан[аоу] відповід|відповідь (була )?дан", t.lower()):
                continue
            if o.get("finish_reason") != "stop":
                continue
            if meth == "pot":
                ans = o.get("pot", {}).get("ans")
                if ans is None or canon(ans) != gold:
                    continue
                e = t.rfind("```")
                tgt = t[: e + 3].strip()
                if (
                    hint == 2
                    and re.search("(?<![\\d.])" + re.escape(gold) + "(?![\\d.])", tgt)
                    and (not re.search("(?<![\\d.])" + re.escape(gold) + "(?![\\d.])", tr.loc[i].statement))
                ):
                    continue
            else:
                p = extract(t)
                if p is None or canon(p) != gold or "```" in t:
                    continue
                m = list(re.finditer("відповідь\\s*:", t, flags=re.I))[-1]
                tgt = t[: m.start()].rstrip() + "\nВідповідь: " + gold
            (okr if hint == 2 else okh if hint else ok)[meth][i].append(tgt)
skills = sorted(tr.loc[list(MP)].skill.unique())
choice = {}
for s in skills:
    ids = [i for i in MP if tr.loc[i].skill == s]
    rate = {
        m: sum((1 for i in ids if ok[m][i])) / max(1, sum((1 for i in ids if tried[m][i])))
        for m in ("pot", "cot")
    }
    full_cot = sum((1 for i in ids if tried["cot"][i])) >= sum((1 for i in ids if tried["pot"][i]))
    choice[s] = (
        "pot" if rate["pot"] >= rate["cot"] or not full_cot else "cot",
        round(rate["pot"], 2),
        round(rate["cot"], 2),
    )
if a.choice:
    choice = {k: tuple(v) for k, v in json.load(open(a.choice))["choice"].items()}
n = collections.Counter()
miss = []
with open(a.out, "w") as f:
    for i in MP:
        s = tr.loc[i].skill
        m = choice[s][0]
        o = "cot" if m == "pot" else "pot"
        if okh[m][i]:
            src = m
            tgt = min(okh[m][i], key=len)
            n[m, src, "hint"] += 1
        else:
            src = m if ok[m][i] else o if ok[o][i] else None
            if src is None:
                rs = m if okr[m][i] else o if okr[o][i] else None
                if rs is None:
                    miss.append(i)
                    continue
                for tgt in sorted(set(okr[rs][i]), key=len)[: a.rat_k]:
                    f.write(
                        json.dumps(
                            {
                                "id": i,
                                "skill": s,
                                "method": rs,
                                "messages": MP[i]["messages"] + [{"role": "assistant", "content": tgt}],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    n[m, rs, "rat"] += 1
                continue
            tgt = min(ok[src][i], key=len)
            n[m, src] += 1
        f.write(
            json.dumps(
                {
                    "id": i,
                    "skill": s,
                    "method": src,
                    "messages": MP[i]["messages"] + [{"role": "assistant", "content": tgt}],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
json.dump({"choice": choice, "missing": miss}, open(a.out + ".meta.json", "w"), ensure_ascii=False, indent=0)
print("per-skill method (pot rate, cot rate):", choice)
print("rows by (skill method, used):", dict(n))
print("missing", len(miss), dict(collections.Counter((tr.loc[i].skill for i in miss))))
