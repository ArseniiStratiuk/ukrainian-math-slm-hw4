"""Write runs/RUN/errors_categorised.csv from a manual {number: (category, note)} mapping over errors_sample.md.
Categories: format | arithmetic (error inside one calculation, incl. broken column / place-value procedure) |
misreading Ukrainian (answers a different quantity than the question asks) | multi-step logic (wrong method or rule:
GCD/LCM, rounding, divisibility, unit factor) | truncation (hit max_new_tokens)."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import re
import csv
import collections


def write(run, groups):
    t = open(f"{ROOT}/runs/{run}/errors_sample.md").read()
    rows = [
        re.match(r"(\d+)\. (\S+) (\S+) gold=(\S*) pred=(.*?) finish", b.split("\n")[0]).groups()
        for b in t.split("\n## ")[1:]
    ]
    C = {}
    for nums, cat, note in groups:
        for n in nums:
            assert n not in C, n
            C[n] = (cat, note)
    assert sorted(C) == list(range(1, len(rows) + 1)), set(range(1, len(rows) + 1)) - set(C)
    with open(f"{ROOT}/runs/{run}/errors_categorised.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "id", "skill", "gold", "pred", "category", "note"])
        for r in rows:
            n = int(r[0])
            w.writerow([n, r[1], r[2], r[3], r[4], *C[n]])
    print(run, collections.Counter(v[0] for v in C.values()))


R = range
write(
    "mamay_cot_fmt",
    [
        ([1], "format", 'no "Відповідь:" line (value itself right)'),
        ([2, 4, 5, 6], "format", "decimal comma instead of dot"),
        ([3], "arithmetic", "decimal point shifted the wrong way"),
        (
            R(7, 15),
            "arithmetic",
            "decimal subtraction without borrowing (subtracts fractional parts as integers)",
        ),
        ([15, 16, 17], "misreading Ukrainian", "asked only the fractional part, gave the whole mixed number"),
        (
            [18, 19, 22, 23],
            "multi-step logic",
            'wrong rule for "largest number to reduce by" (answers 1 or the new denominator instead of the GCD)',
        ),
        (
            [20, 21],
            "misreading Ukrainian",
            "answered a different quantity than asked (reduced fraction / denominator)",
        ),
        (
            [24, 25, 33, 34, 35, 36, 37, 38, 42],
            "arithmetic",
            "wrong multi-digit multiplication/division/subtraction",
        ),
        ([26], "arithmetic", "wrong remainder (46:12 remainder 12)"),
        ([27], "arithmetic", "counted 3 listed numbers as 4"),
        ([28, 29], "multi-step logic", "wrong divisibility rule (ends in 5 => divisible by 10)"),
        ([30, 31, 32], "multi-step logic", "wrong GCD/LCM procedure"),
        ([39, 40, 41], "multi-step logic", "wrong rounding procedure (truncates or drops place value)"),
        (
            [43, 44],
            "misreading Ukrainian",
            'read "discount is 5% and that is 26 грн" as the price after discount being 26',
        ),
        ([45, 46, 47, 48], "multi-step logic", "wrong unit conversion factor (cm->dm /100, ц->т /100)"),
        ([49, 50], "arithmetic", "minutes to seconds sum off by 60"),
    ],
)
write(
    "gemma_cot_fmt",
    [
        ([1, 2, 3, 5, 7, 8], "format", "decimal comma instead of dot"),
        ([4], "format", "trailing zero (7.0)"),
        ([6], "format", "D-MUL10: 20.7 instead of required 207/10"),
        ([15], "format", "0.8 instead of fraction 4/5"),
        (R(9, 13), "arithmetic", "decimal subtraction with broken place-value steps"),
        ([13, 14], "misreading Ukrainian", "asked only the fractional part, gave the whole mixed number"),
        (
            [16, 17, 18, 19, 20, 22],
            "misreading Ukrainian",
            "asked for numerator/denominator/the number, gave the whole reduced fraction",
        ),
        ([21, 23, 24], "multi-step logic", "wrong GCD / incomplete reduction"),
        ([25], "arithmetic", "1113/21 computed as 52.76"),
        (R(26, 34), "arithmetic", "3-digit addition with broken place-value decomposition"),
        ([35, 36], "arithmetic", "2-digit multiplication, extra steps corrupt result"),
        (R(43, 50), "arithmetic", "3-digit subtraction without borrowing / broken decomposition"),
        ([34], "multi-step logic", "wrong LCM (multiplied the numbers)"),
        ([37, 38, 40, 41, 42], "multi-step logic", "wrong rounding rule / looks at wrong digit"),
        ([39], "truncation", 'loops "Округлимо до десятків" until 1024 tokens'),
        ([50], "multi-step logic", "wrong unit factor (1 т = 100 ц)"),
    ],
)
