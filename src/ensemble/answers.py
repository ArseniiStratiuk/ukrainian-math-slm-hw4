"""Compact answer store used by the ensemble steps and the notebooks.

runs/answers/{val,test}.json holds, for every model run, only (id, canonical answer, is_program) per generation,
so the voting and stacking can be re-run without the full model outputs.
build_store() creates the files from the raw generation files (one-time step); load_store() reads them.
"""

import csv
import json
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402
from score import canon, extract  # noqa: E402

# The three fine-tuned models that vote. For each: the greedy answer file and the sampled answers file (T=0.7).
# On test, v3 and v6 have samples only for the 6 weak skills, so on val their weak-skill sample files are used too.
RAW_FILES = {
    "val": {
        "v3_greedy": "runs/sft_v3/out/sft_v3__mix.exec2.jsonl",
        "v3_samples": "runs/sft_v4sc/out/sft_v3__valw_mix.n4t0.7.exec2.jsonl",
        "v5_greedy": "runs/sft_v5/out/sft_v5__mix.exec2.jsonl",
        "v5_samples": "runs/sc_v5wide/out/sft_v5__valall_mix.n4t0.7.exec2.jsonl",
        "v6_greedy": "runs/sft_v6/out/sft_v6__mix.exec2.jsonl",
        "v6_samples": "runs/sft_v6/out/sft_v6__valw_mix.n4t0.7.exec2.jsonl",
    },
    "test": {
        "v3_greedy": "runs/sft_v3/out/sft_v3all__test_mix.exec2.jsonl",
        "v3_samples": "runs/sft_v4sc/out/sft_v3all__testw_mix.n4t0.7.exec2.jsonl",
        "v5_greedy": "runs/sft_v5/out/sft_v5all__test_mix.exec2.jsonl",
        "v5_samples": "runs/sc_v5widetest/out/sft_v5all__testall_mix.n4t0.7.exec2.jsonl",
        "v6_greedy": "runs/sft_v6/out/sft_v6all__test_mix.exec2.jsonl",
        "v6_samples": "runs/sft_v6/out/sft_v6all__testw_mix.n4t0.7.exec2.jsonl",
    },
}
RUN_ORDER = ["v3_greedy", "v3_samples", "v5_greedy", "v5_samples", "v6_greedy", "v6_samples"]


def _read_generations(path):
    rows = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            answer = canon(extract(rec["text"])) or None
            is_program = rec["text"].lstrip().startswith("```python") or "pot" in rec
            rows.append([rec["id"], answer, int(is_program)])
    return rows


def build_store(raw_root, out_dir=None):
    """Read the raw generation files under raw_root and write runs/answers/{val,test}.json."""
    out_dir = out_dir or os.path.join(ROOT, "runs", "answers")
    os.makedirs(out_dir, exist_ok=True)
    for split, files in RAW_FILES.items():
        store = {"runs": {name: _read_generations(os.path.join(raw_root, files[name])) for name in RUN_ORDER}}
        if split == "val":
            with open(os.path.join(ROOT, "data", "val_ids.csv")) as f:
                id_rows = list(csv.DictReader(f))
            final = {}
            with open(os.path.join(raw_root, "runs/sc_v5wide/out/sft_v5__val_votedall.jsonl")) as f:
                for line in f:
                    rec = json.loads(line)
                    final[rec["id"]] = canon(extract(rec["text"])) or None
        else:
            with open(os.path.join(raw_root, "data", "test.csv")) as f:
                id_rows = list(csv.DictReader(f))
            with open(os.path.join(raw_root, "submissions", "s6_sft_v5all_scall_fb.csv")) as f:
                final = {r["id"]: canon(r["answer"]) or None for r in csv.DictReader(f)}
        store["ids"] = [r["id"] for r in id_rows]
        store["skills"] = {r["id"]: r["skill"] for r in id_rows}
        # v5_final = the answer of the best single model with voting (s6 on test, its train-part twin on val)
        store["v5_final"] = final
        with open(os.path.join(out_dir, f"{split}.json"), "w") as f:
            json.dump(store, f, ensure_ascii=False, separators=(",", ":"))


def load_store(split):
    with open(os.path.join(ROOT, "runs", "answers", f"{split}.json")) as f:
        return json.load(f)


def load_val_gold():
    """Gold answers of the 458 validation rows (needs data/train.csv from Kaggle)."""
    with open(os.path.join(ROOT, "data", "train.csv"), newline="") as f:
        gold = {r["id"]: canon(r["answer"]) for r in csv.DictReader(f)}
    return {i: gold[i] for i in load_store("val")["ids"]}


if __name__ == "__main__":
    build_store(sys.argv[1] if len(sys.argv) > 1 else ROOT)
