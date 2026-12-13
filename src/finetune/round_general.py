"""v6: generality test for N-ROUND Python targets (training-data filter only; never used at inference).
A model-written program for 'Округли число N до <place>' is kept only if, after replacing the literal N in the code with
other numbers, it still prints the correct half-up rounding for all of them (so the code computes, it does not guess).
Test numbers are fixed: for each place p, 15 numbers incl. exact halves with even and odd k (k*p + p/2, half-up) and digit-9 carries.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402  (config also puts every src/ subfolder on sys.path)

import re, sys, random
from pot_exec import code_of, run

PLACE = {"десятків": 10, "сотень": 100, "тисяч": 1000}


def tests(p):
    r = random.Random(p)
    xs = [
        2 * p + p // 2,
        3 * p + p // 2,
        4 * p + p // 2,
        9 * p + p // 2,
        26 * p + p // 2,
        99 * p + p // 2 - 1,
        47 * p + p // 2 + 1,
        10 * p - 1,
        100 * p - 1,
    ]
    xs += [r.randrange(p * 2, p * 1000) for _ in range(6)]
    return xs


def parse(statement):
    m = re.search("число\\s+(\\d[\\d ]*)\\s*до\\s+(десятків|сотень|тисяч)", statement)
    return (int(m.group(1).replace(" ", "")), PLACE[m.group(2)]) if m else (None, None)


def is_general(statement, text):
    n, p = parse(statement)
    c = code_of(text)
    if n is None or c is None:
        return False
    pat = re.compile("(?<![\\d.])" + str(n) + "(?![\\d.])")
    if not pat.search(c):
        return False
    for x in tests(p):
        exp = (x + p // 2) // p * p
        r = run(pat.sub(str(x), c))
        if r.get("ans") != str(exp):
            return False
    return True
