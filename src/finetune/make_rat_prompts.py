"""STaR rationalization prompts (v5): for training rows that still have NO correct self-generated sample after greedy, sampling
and hint-guided generation (the 'missing' list of the v3 mixes), give the model the hints AND the gold answer from train.csv
(competition training labels) and ask it to write a solution that derives that answer from the data. Never used at inference.
tprat_* = missing train-part rows (for the train-part twin); vrat_* = missing val rows (ONLY for the all-train model).
usage: make_rat_prompts.py"""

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
miss = json.load(open(f"{H}/runs/sft_v3/sft/all_mix_v3.jsonl.meta.json"))["missing"]
tpm = json.load(open(f"{H}/runs/sft_v3/sft/tp_mix_v3.jsonl.meta.json"))["missing"]
assert set(tpm) == {i for i in miss if i not in val}
head = {}
for m in ("pot", "cot"):
    c = json.loads(open(f"{H}/prompts/tphint_{m}.jsonl").readline())["messages"][0]["content"]
    head[m] = c[: c.index("Задача:")]
TAIL = {
    "pot": "\n\nПравильна відповідь: {g}. Напиши програму, яка обчислює саме цю відповідь з чисел задачі (не записуй готову відповідь числом).",
    "cot": "\n\nПравильна відповідь: {g}. Розв'яжи задачу крок за кроком так, щоб прийти саме до цієї відповіді. Не згадуй, що відповідь була дана.",
}
for split, ids in (("tprat", [i for i in miss if i not in val]), ("vrat", [i for i in miss if i in val])):
    for m in ("pot", "cot"):
        with open(f"{H}/prompts/{split}_{m}.jsonl", "w") as f:
            for i in ids:
                r = tr.loc[i]
                hints = json.loads(r.hints)
                txt = (
                    head[m]
                    + "Задача: "
                    + r.statement
                    + "\n\nПідказки:\n"
                    + "\n".join(f"{k+1}. {h}" for k, h in enumerate(hints))
                    + TAIL[m].format(g=r.answer)
                )
                f.write(
                    json.dumps({"id": i, "messages": [{"role": "user", "content": txt}]}, ensure_ascii=False)
                    + "\n"
                )
    print(split, len(ids))
