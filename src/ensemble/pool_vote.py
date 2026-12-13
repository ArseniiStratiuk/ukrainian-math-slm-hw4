"""Pooled majority vote over three fine-tuned models (submission s7).

For each problem, every answer from v3, v5 and v6 (greedy answer and sampled answers) is one vote.
The most common answer wins. A tie goes to the v5 final answer, then to the v5 greedy answer.
usage: python src/ensemble/pool_vote.py   (prints the val score and writes submissions/s7_pool_v3v5v6.csv)
"""

import collections
import csv
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402
from answers import RUN_ORDER, load_store, load_val_gold  # noqa: E402


def collect_votes(store):
    """id -> list of all non-empty answers, in a fixed order (v3, v5, v6; greedy before samples)."""
    votes = collections.defaultdict(list)
    for name in RUN_ORDER:
        for row_id, answer, _ in store["runs"][name]:
            if answer:
                votes[row_id].append(answer)
    return votes


def pooled_vote(store):
    votes = collect_votes(store)
    v5_greedy = {row_id: answer for row_id, answer, _ in store["runs"]["v5_greedy"]}
    final = store["v5_final"]
    result = {}
    for row_id in store["ids"]:
        counts = collections.Counter(votes[row_id])
        if not counts:
            result[row_id] = final.get(row_id)
            continue
        top = max(counts.values())
        tied = [answer for answer, n in counts.items() if n == top]
        if final.get(row_id) in tied:
            result[row_id] = final[row_id]
        elif v5_greedy.get(row_id) in tied:
            result[row_id] = v5_greedy[row_id]
        else:
            result[row_id] = tied[0]
    return result


def write_submission(answers, ids, path, fallback=None):
    """Write id,answer rows in the given id order; empty answers come from the fallback dict."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        for row_id in ids:
            writer.writerow([row_id, answers.get(row_id) or fallback[row_id]])


def accuracy(pred, gold):
    return sum(pred[i] == gold[i] for i in gold)


if __name__ == "__main__":
    val = load_store("val")
    gold = load_val_gold()
    print("val pooled vote:", accuracy(pooled_vote(val), gold), "/", len(gold))
    print("val v5 final (s6 twin):", accuracy(val["v5_final"], gold), "/", len(gold))
    test = load_store("test")
    out = os.path.join(ROOT, "submissions", "s7_pool_v3v5v6.csv")
    write_submission(pooled_vote(test), test["ids"], out, fallback=test["v5_final"])
    print("wrote", out)
