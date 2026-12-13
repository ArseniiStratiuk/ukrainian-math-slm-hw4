"""v6: reasoning-consistency checks for self-generated CoT targets (rejection sampling checks only the final answer, so
'lucky-correct' targets with false steps get in). Rules are written from TRAIN targets only (no val used):
 N-ROUND: reject if a digit is compared to 5 the wrong way ('8 менше п'яти', '6 < 5', '3 більше 5'), or if the text names a
          rounded number other than gold that is not one of the two neighbours floor/ceil to the requested place.
 units  : reject if the text states a false conversion fact '1 <unit> = k <unit>' (mass, length).
usage: python check_targets.py MIX.jsonl  -> prints flagged rows per skill;   import: bad_reason(skill, statement, text)
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402  (config also puts every src/ subfolder on sys.path)

import re
import json
import sys
import collections

NUM = "(\\d+)"
FALSE_LT = re.compile(
    "(?<![\\d.,])(\\d)\\)?\\s*(?:—|-|–)?\\s*(?:менша|менше|<)\\s*(?:за|від|ніж)?\\s*(?:п'яти|п’яти|5)(?!\\d)(?![.,]\\d)"
)
FALSE_GE = re.compile(
    "(?<![\\d.,])(\\d)\\)?\\s*(?:—|-|–)?\\s*(?:більша|більше|>=|≥|>)\\s*(?:або\\s+дорівнює\\s*)?(?:за|від|ніж)?\\s*(?:п'яти|п’яти|5)(?!\\d)(?![.,]\\d)"
)
PLACE = {"десятків": 10, "сотень": 100, "тисяч": 1000}
UNITS = {
    "т": 1000000,
    "ц": 100000,
    "кг": 1000,
    "г": 1,
    "км": 1000000,
    "м": 1000,
    "дм": 100,
    "см": 10,
    "мм": 1,
}
MASS = {"т", "ц", "кг", "г"}
FACT = re.compile(
    "(?<![\\d.,])1\\s*(т|ц|кг|г|км|м|дм|см|мм)\\b\\.?\\s*=\\s*(\\d+(?:[.,]\\d+)?)\\s*(т|ц|кг|г|км|м|дм|см|мм)\\b"
)


def bad_reason(skill, statement, text):
    if skill == "N-ROUND":
        m = re.search("число\\s+(\\d[\\d ]*)\\s*до\\s+(десятків|сотень|тисяч)", statement)
        if m:
            n = int(m.group(1).replace(" ", ""))
            p = PLACE[m.group(2)]
            for d in FALSE_LT.findall(text):
                if int(d) >= 5:
                    return "false_lt"
            for d in FALSE_GE.findall(text):
                if int(d) < 5:
                    return "false_ge"
            ok = {n // p * p, (n // p + 1) * p, n}
            for x in re.findall("(?<![\\d.,])\\d+(?![\\d.,])", text.replace("\u202f", "")):
                x = int(x)
                if x >= 10 and x % 10 == 0 and (abs(x - n) < p) and (x not in ok):
                    return f"wrong_round_{x}"
    for a, v, b in FACT.findall(text):
        if (a in MASS) != (b in MASS):
            continue
        try:
            val = float(v.replace(" ", "").replace(",", "."))
        except ValueError:
            continue
        if abs(val - UNITS[a] / UNITS[b]) > 1e-09:
            return f"false_fact_1{a}={v}{b}"
    return None


if __name__ == "__main__":
    import pandas as pd

    tr = pd.read_csv(ROOT + "/data/train.csv", dtype=str, keep_default_na=False).set_index("id")
    c = collections.Counter()
    tot = collections.Counter()
    rows = collections.defaultdict(set)
    allrows = collections.defaultdict(set)
    for l in open(sys.argv[1]):
        o = json.loads(l)
        s = o["skill"]
        t = o["messages"][-1]["content"]
        tot[s] += 1
        allrows[s].add(o["id"])
        r = bad_reason(s, tr.loc[o["id"]].statement, t) if o["method"] == "cot" else None
        if r:
            c[s] += 1
            rows[s].add(o["id"])
            print(o["id"], s, r) if len(sys.argv) > 2 else None
    for s in sorted(c):
        print(
            f"{s}: flagged {c[s]}/{tot[s]} examples; rows with all examples flagged: {len([i for i in rows[s]])} of {len(allrows[s])}"
        )
