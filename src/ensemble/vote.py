"""Self-consistency vote on weak skills. Candidates per row = greedy answer (first, wins ties) + n sampled answers (T=0.7), all canon()'d.
Rule fixed before looking at val: answer = most frequent non-empty candidate; ties -> greedy answer if among the tied, else first sampled.
usage: vote.py GREEDY_EXEC.jsonl SAMPLES_EXEC.jsonl OUT.jsonl   (OUT has same format as GREEDY with 'text' replaced by 'Відповідь: x' for voted rows)
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402  (config also puts every src/ subfolder on sys.path)

import json, sys, collections
from score import extract, canon

g, s, o = sys.argv[1:4]
G = {}
for l in open(g):
    r = json.loads(l)
    G[r["id"]] = r
S = collections.defaultdict(list)
for l in open(s):
    r = json.loads(l)
    S[r["id"]].append(canon(extract(r["text"])) or None)
ch = 0
with open(o, "w") as f:
    for i, r in G.items():
        if i in S:
            ga = canon(extract(r["text"])) or None
            c = collections.Counter([x for x in [ga] + S[i] if x])
            if c:
                top = max(c.values())
                best = [a for a, n in c.items() if n == top]
                a = ga if ga in best else best[0]
                if a != ga:
                    ch += 1
                r = dict(r)
                r["text"] = "Відповідь: " + a
                r["voted"] = True
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("rows changed vs greedy:", ch)
