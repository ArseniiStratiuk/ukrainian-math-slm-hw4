"""Test outputs (JSONL from gen_*.py, already passed through pot_exec.py if PoT) -> submission CSV (id,answer as strings).
Same extractor + canon() as validation scoring. Missing answers -> '0'. Validates ids/order/row count vs sample_submission.
usage: make_submission.py TEST_OUTPUTS.jsonl SUBMISSION.csv"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import json
import sys
import csv
from score import extract, canon
import pandas as pd

O = {}
for l in open(sys.argv[1]):
    o = json.loads(l)
    O[o["id"]] = o
ss = pd.read_csv((ROOT + "/data/sample_submission.csv"), dtype=str, keep_default_na=False)
ans = []
miss = 0
for i in ss.id:
    p = canon(extract(O[i]["text"])) if i in O else None
    if p is None or p == "":
        p = "0"
        miss += 1
    ans.append(p)
out = pd.DataFrame({"id": ss.id, "answer": ans})
assert len(out) == len(ss) == 3561 and list(out.id) == list(ss.id) and list(out.columns) == list(ss.columns)
out.to_csv(sys.argv[2], index=False, quoting=csv.QUOTE_MINIMAL)
print(sys.argv[2], len(out), "rows; missing answers filled with 0:", miss)
