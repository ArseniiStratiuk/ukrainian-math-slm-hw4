"""Build an SFT file from self-generated outputs on the TRAIN PART only (rejection sampling: keep a sample only if its
answer, after the same extractor + canon() used for scoring, equals the gold answer of that train row).
usage: build_sft.py MODE PROMPTS.jsonl OUT_SFT.jsonl GEN1.jsonl [GEN2.jsonl ...]
MODE=cot : target = model text with everything after the last 'Відповідь:' replaced by the gold answer string.
MODE=pot : GEN files must be pot_exec outputs; target = the model text up to the end of its code block (no answer line;
           the answer comes from executing the code). Rows already in OUT are not duplicated; one target per row
           (shortest correct sample). Prints coverage."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import json
import sys
import re
import collections
from score import extract, canon
import pandas as pd

mode, prompts_file, out_path, *gen_files = sys.argv[1:]
train = pd.read_csv((ROOT + "/data/train.csv"), dtype=str, keep_default_na=False).set_index("id")
val_ids = set(pd.read_csv((ROOT + "/data/val_ids.csv"), dtype=str).id)
prompts = {json.loads(line)["id"]: json.loads(line) for line in open(prompts_file)}
best = {}
for gen_file in gen_files:
    for line in open(gen_file):
        record = json.loads(line)
        row_id = record["id"]
        assert row_id not in val_ids, "val row in SFT source!"
        if record.get("finish_reason") != "stop":
            continue
        gold = train.loc[row_id].answer
        text = record["text"]
        if mode == "cot":
            pred = extract(text)
            if pred is None or canon(pred) != gold:
                continue
            last_match = list(re.finditer(r"відповідь\s*:", text, flags=re.I))[-1]
            target = text[: last_match.start()] + "Відповідь: " + gold
        else:
            answer = record.get("pot", {}).get("ans")
            if answer is None or canon(answer) != gold:
                continue
            code_end = text.rfind("```")
            target = text[: code_end + 3].strip()
        # Keep one target per problem: the shortest correct solution.
        if row_id not in best or len(target) < len(best[row_id]):
            best[row_id] = target
with open(out_path, "w") as out_file:
    for row_id, target in best.items():
        out_file.write(
            json.dumps(
                {
                    "id": row_id,
                    "skill": train.loc[row_id].skill,
                    "messages": prompts[row_id]["messages"] + [{"role": "assistant", "content": target}],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
missing = [row_id for row_id in prompts if row_id not in best]
print(
    f"{mode}: {len(best)}/{len(prompts)} rows have a correct sample; missing by skill:",
    dict(collections.Counter(train.loc[row_id].skill for row_id in missing)),
)
json.dump(missing, open(out_path + ".missing.json", "w"))
