"""v6: generality test for N-ROUND Python targets (training-data filter only; never used at inference).
A model-written program for 'Округли число N до <place>' is kept only if, after replacing the literal N in the code with
other numbers, it still prints the correct half-up rounding for all of them (so the code computes, it does not guess).
Test numbers are fixed: for each place p, 15 numbers incl. exact halves with even and odd k (k*p + p/2, half-up) and digit-9 carries.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)

import re
import sys
import random
from pot_exec import code_of, run

PLACE = {"десятків": 10, "сотень": 100, "тисяч": 1000}


def tests(place):
    rng = random.Random(place)
    numbers = [
        2 * place + place // 2,
        3 * place + place // 2,
        4 * place + place // 2,
        9 * place + place // 2,
        26 * place + place // 2,
        99 * place + place // 2 - 1,
        47 * place + place // 2 + 1,
        10 * place - 1,
        100 * place - 1,
    ]
    numbers += [rng.randrange(place * 2, place * 1000) for _ in range(6)]
    return numbers


def parse(statement):
    match = re.search(r"число\s+(\d[\d ]*)\s*до\s+(десятків|сотень|тисяч)", statement)
    return (int(match.group(1).replace(" ", "")), PLACE[match.group(2)]) if match else (None, None)


def is_general(statement, text):
    number, place = parse(statement)
    code = code_of(text)
    if number is None or code is None:
        return False
    pattern = re.compile(r"(?<![\d.])" + str(number) + r"(?![\d.])")
    if not pattern.search(code):
        return False
    for test_number in tests(place):
        expected = (test_number + place // 2) // place * place
        result = run(pattern.sub(str(test_number), code))
        if result.get("ans") != str(expected):
            return False
    return True
