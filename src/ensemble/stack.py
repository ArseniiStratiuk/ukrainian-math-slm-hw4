"""Stacker over the pooled answers (submission s9).

Each distinct answer of a problem becomes one candidate row with simple features (votes per model, vote share,
which models gave it greedily, rank, margin, skill, answer type, share of votes from Python programs).
A small gradient-boosting classifier predicts "this candidate is correct"; the best-scored candidate per problem wins.
usage: python src/ensemble/stack.py   (5-fold CV on val, then trains on all val rows and writes submissions/s9_stack_hgb.csv)
"""

import collections
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402
from answers import RUN_ORDER, load_store, load_val_gold  # noqa: E402
from pool_vote import accuracy, write_submission  # noqa: E402

FEATURES = [
    "votes_v3",
    "votes_v5",
    "votes_v6",
    "votes_total",
    "vote_share",
    "greedy_v3",
    "greedy_v5",
    "greedy_v6",
    "is_v5_final",
    "rank",
    "margin",
    "n_candidates",
    "skill",
    "answer_type",
    "program_share",
    "answer_length",
]


def answer_type(answer):
    """0 = integer, 1 = decimal, 2 = fraction."""
    return 2 if "/" in answer else (1 if "." in answer else 0)


def candidate_table(store, skill_names):
    """Return a list of (row_id, answer, feature_vector), grouped by problem."""
    votes = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(3)))
    program_votes = collections.defaultdict(lambda: collections.defaultdict(float))
    greedy = collections.defaultdict(dict)
    for name in RUN_ORDER:
        model = RUN_ORDER.index(name) // 2  # 0 = v3, 1 = v5, 2 = v6
        for row_id, answer, is_program in store["runs"][name]:
            if not answer:
                continue
            votes[row_id][answer][model] += 1
            if is_program:
                program_votes[row_id][answer] += 1
            if name.endswith("greedy"):
                greedy[row_id][model] = answer
    table = []
    for row_id in store["ids"]:
        candidates = votes[row_id]
        if not candidates:
            continue
        totals = {a: v.sum() for a, v in candidates.items()}
        n_votes = sum(totals.values())
        skill = store["skills"][row_id]
        for answer, per_model in candidates.items():
            total = totals[answer]
            rank = 1 + sum(1 for x in totals.values() if x > total)
            next_best = max([x for b, x in totals.items() if b != answer], default=0)
            features = [
                per_model[0],
                per_model[1],
                per_model[2],
                total,
                total / n_votes,
                int(greedy[row_id].get(0) == answer),
                int(greedy[row_id].get(1) == answer),
                int(greedy[row_id].get(2) == answer),
                int(store["v5_final"].get(row_id) == answer),
                rank,
                total - next_best,
                len(candidates),
                skill_names.index(skill) if skill in skill_names else -1,
                answer_type(answer),
                program_votes[row_id][answer] / total,
                len(answer),
            ]
            table.append((row_id, answer, features))
    return table


def new_model():
    return HistGradientBoostingClassifier(
        max_depth=3, max_iter=100, learning_rate=0.1, min_samples_leaf=10, random_state=0
    )


def pick_best(table, scores):
    """Highest-scored candidate per problem (first one on ties)."""
    best = {}
    for (row_id, answer, _), score in zip(table, scores):
        if row_id not in best or score > best[row_id][0]:
            best[row_id] = (score, answer)
    return {row_id: answer for row_id, (_, answer) in best.items()}


def cross_validate(store, gold, folds=5):
    skill_names = sorted(set(store["skills"].values()))
    table = candidate_table(store, skill_names)
    X = np.array([t[2] for t in table], float)
    y = np.array([int(t[1] == gold[t[0]]) for t in table])
    row_of = np.array([t[0] for t in table])
    ids = store["ids"]
    predictions = {}
    for train_idx, test_idx in KFold(folds, shuffle=True, random_state=0).split(ids):
        train_ids = {ids[j] for j in train_idx}
        in_train = np.array([r in train_ids for r in row_of])
        model = new_model().fit(X[in_train], y[in_train])
        held_out = [table[k] for k in np.where(~in_train)[0]]
        predictions.update(pick_best(held_out, model.predict_proba(X[~in_train])[:, 1]))
    return predictions, X, y


def fit_and_predict(val_store, gold, test_store):
    skill_names_val = sorted(set(val_store["skills"].values()))
    val_table = candidate_table(val_store, skill_names_val)
    X = np.array([t[2] for t in val_table], float)
    y = np.array([int(t[1] == gold[t[0]]) for t in val_table])
    model = new_model().fit(X, y)
    skill_names_test = sorted(set(test_store["skills"].values()))
    test_table = candidate_table(test_store, skill_names_test)
    scores = model.predict_proba(np.array([t[2] for t in test_table], float))[:, 1]
    return pick_best(test_table, scores)


if __name__ == "__main__":
    val, test = load_store("val"), load_store("test")
    gold = load_val_gold()
    oof, _, _ = cross_validate(val, gold)
    print("val out-of-fold accuracy:", accuracy(oof, gold), "/", len(gold))
    out = os.path.join(ROOT, "submissions", "s9_stack_hgb.csv")
    write_submission(fit_and_predict(val, gold, test), test["ids"], out, fallback=test["v5_final"])
    print("wrote", out)
