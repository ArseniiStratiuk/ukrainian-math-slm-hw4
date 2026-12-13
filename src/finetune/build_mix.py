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
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import json
import sys
import re
import collections
import argparse
from score import extract, canon
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--pot", nargs="*", default=[])
parser.add_argument("--cot", nargs="*", default=[])
parser.add_argument("--hintpot", nargs="*", default=[])
parser.add_argument("--ratpot", nargs="*", default=[])
parser.add_argument("--ratcot", nargs="*", default=[])
parser.add_argument(
    "--rat_k",
    type=int,
    default=3,
    help="v5: up to k distinct correct rationalized samples per row that has no other correct sample",
)
parser.add_argument("--hintcot", nargs="*", default=[])
parser.add_argument("--allow_val", action="store_true", help="final all-train model only")
parser.add_argument(
    "--choice",
    default=None,
    help="meta.json whose per-skill choice to reuse (e.g. chosen from greedy runs only)",
)
parser.add_argument("--mixprompts", default=(ROOT + "/prompts/trainpart_mix.jsonl"))
args = parser.parse_args()
train = pd.read_csv((ROOT + "/data/train.csv"), dtype=str, keep_default_na=False).set_index("id")
val_ids = set(pd.read_csv((ROOT + "/data/val_ids.csv"), dtype=str).id)
mix_prompts = {json.loads(line)["id"]: json.loads(line) for line in open(args.mixprompts)}
correct = {"pot": collections.defaultdict(list), "cot": collections.defaultdict(list)}
correct_hint = {"pot": collections.defaultdict(list), "cot": collections.defaultdict(list)}
correct_rat = {"pot": collections.defaultdict(list), "cot": collections.defaultdict(list)}
tried = {"pot": collections.Counter(), "cot": collections.Counter()}
for gen_method, files, hint in (
    ("pot", args.pot, 0),
    ("cot", args.cot, 0),
    ("pot", args.hintpot, 1),
    ("cot", args.hintcot, 1),
    ("pot", args.ratpot, 2),
    ("cot", args.ratcot, 2),
):
    for gen_file in files:
        for line in open(gen_file):
            record = json.loads(line)
            row_id = record["id"]
            assert args.allow_val or row_id not in val_ids
            gold = train.loc[row_id].answer
            text = record["text"]
            if not hint:
                tried[gen_method][row_id] += 1
            elif "підказ" in text.lower():
                continue  # hint-guided sample must not mention the hints
            if hint == 2 and re.search(r"правильн|дан[аоу] відповід|відповідь (була )?дан", text.lower()):
                continue  # rationalized sample must not mention the given answer
            if record.get("finish_reason") != "stop":
                continue
            if gen_method == "pot":
                answer = record.get("pot", {}).get("ans")
                if answer is None or canon(answer) != gold:
                    continue
                code_end = text.rfind("```")
                target = text[: code_end + 3].strip()
                if (
                    hint == 2
                    and re.search(r"(?<![\d.])" + re.escape(gold) + r"(?![\d.])", target)
                    and not re.search(
                        r"(?<![\d.])" + re.escape(gold) + r"(?![\d.])", train.loc[row_id].statement
                    )
                ):
                    continue  # code must compute the answer, not hard-code it
            else:
                pred = extract(text)
                if pred is None or canon(pred) != gold or "```" in text:
                    continue
                last_match = list(re.finditer(r"відповідь\s*:", text, flags=re.I))[-1]
                target = text[: last_match.start()].rstrip() + "\nВідповідь: " + gold
            (correct_rat if hint == 2 else correct_hint if hint else correct)[gen_method][row_id].append(
                target
            )
skills = sorted(train.loc[list(mix_prompts)].skill.unique())
choice = {}
for skill in skills:
    ids = [row_id for row_id in mix_prompts if train.loc[row_id].skill == skill]
    # Success rate of each method (Python program vs step-by-step text) on this skill in the training part.
    rate = {
        method: sum(1 for row_id in ids if correct[method][row_id])
        / max(1, sum(1 for row_id in ids if tried[method][row_id]))
        for method in ("pot", "cot")
    }
    full_cot = sum(1 for row_id in ids if tried["cot"][row_id]) >= sum(
        1 for row_id in ids if tried["pot"][row_id]
    )  # cot rate comparable only if cot was tried on all rows
    choice[skill] = (
        "pot" if (rate["pot"] >= rate["cot"] or not full_cot) else "cot",
        round(rate["pot"], 2),
        round(rate["cot"], 2),
    )
if args.choice:
    choice = {key: tuple(value) for key, value in json.load(open(args.choice))["choice"].items()}
counts = collections.Counter()
missing = []
with open(args.out, "w") as out_file:
    for row_id in mix_prompts:
        skill = train.loc[row_id].skill
        method = choice[skill][0]
        other_method = "cot" if method == "pot" else "pot"
        if correct_hint[method][row_id]:
            source = method
            target = min(correct_hint[method][row_id], key=len)
            counts[
                (method, source, "hint")
            ] += 1  # hint-guided correct sample preferred (better reasoning on weak skills)
        else:
            source = (
                method
                if correct[method][row_id]
                else (other_method if correct[other_method][row_id] else None)
            )
            if source is None:
                rat_source = (
                    method
                    if correct_rat[method][row_id]
                    else (other_method if correct_rat[other_method][row_id] else None)
                )  # v5: STaR rationalization (gold answer given in the generation prompt only)
                if rat_source is None:
                    missing.append(row_id)
                    continue
                for target in sorted(set(correct_rat[rat_source][row_id]), key=len)[: args.rat_k]:
                    out_file.write(
                        json.dumps(
                            {
                                "id": row_id,
                                "skill": skill,
                                "method": rat_source,
                                "messages": mix_prompts[row_id]["messages"]
                                + [{"role": "assistant", "content": target}],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    counts[(method, rat_source, "rat")] += 1
                continue
            target = min(correct[source][row_id], key=len)
            counts[(method, source)] += 1
        out_file.write(
            json.dumps(
                {
                    "id": row_id,
                    "skill": skill,
                    "method": source,
                    "messages": mix_prompts[row_id]["messages"] + [{"role": "assistant", "content": target}],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
json.dump(
    {"choice": choice, "missing": missing}, open(args.out + ".meta.json", "w"), ensure_ascii=False, indent=0
)
print("per-skill method (pot rate, cot rate):", choice)
print("rows by (skill method, used):", dict(counts))
print("missing", len(missing), dict(collections.Counter(train.loc[row_id].skill for row_id in missing)))
