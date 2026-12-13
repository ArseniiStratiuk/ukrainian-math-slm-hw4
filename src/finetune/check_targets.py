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
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import re
import json
import sys
import collections

NUM = r"(\d+)"
FALSE_LT = re.compile(
    r"(?<![\d.,])(\d)\)?\s*(?:—|-|–)?\s*(?:менша|менше|<)\s*(?:за|від|ніж)?\s*(?:п'яти|п’яти|5)(?!\d)(?![.,]\d)"
)
FALSE_GE = re.compile(
    r"(?<![\d.,])(\d)\)?\s*(?:—|-|–)?\s*(?:більша|більше|>=|≥|>)\s*(?:або\s+дорівнює\s*)?(?:за|від|ніж)?\s*(?:п'яти|п’яти|5)(?!\d)(?![.,]\d)"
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
    r"(?<![\d.,])1\s*(т|ц|кг|г|км|м|дм|см|мм)\b\.?\s*=\s*(\d+(?:[.,]\d+)?)\s*(т|ц|кг|г|км|м|дм|см|мм)\b"
)


def bad_reason(skill, statement, text):
    if skill == "N-ROUND":
        match = re.search(r"число\s+(\d[\d ]*)\s*до\s+(десятків|сотень|тисяч)", statement)
        if match:
            number = int(match.group(1).replace(" ", ""))
            place = PLACE[match.group(2)]
            for digit in FALSE_LT.findall(text):
                if int(digit) >= 5:
                    return "false_lt"
            for digit in FALSE_GE.findall(text):
                if int(digit) < 5:
                    return "false_ge"
            allowed = {number // place * place, (number // place + 1) * place, number}
            for candidate in re.findall(r"(?<![\d.,])\d+(?![\d.,])", text.replace("\u202f", "")):
                candidate = int(candidate)
                if (
                    candidate >= 10
                    and candidate % 10 == 0
                    and abs(candidate - number) < place
                    and candidate not in allowed
                ):
                    return f"wrong_round_{candidate}"
    for unit_from, value_text, unit_to in FACT.findall(text):
        if (unit_from in MASS) != (unit_to in MASS):
            continue
        try:
            value = float(value_text.replace(" ", "").replace(",", "."))
        except ValueError:
            continue
        if abs(value - UNITS[unit_from] / UNITS[unit_to]) > 1e-9:
            return f"false_fact_1{unit_from}={value_text}{unit_to}"
    return None


if __name__ == "__main__":
    import pandas as pd

    train = pd.read_csv((ROOT + "/data/train.csv"), dtype=str, keep_default_na=False).set_index("id")
    flagged = collections.Counter()
    total = collections.Counter()
    flagged_rows = collections.defaultdict(set)
    all_rows = collections.defaultdict(set)
    for line in open(sys.argv[1]):
        record = json.loads(line)
        row_skill = record["skill"]
        target_text = record["messages"][-1]["content"]
        total[row_skill] += 1
        all_rows[row_skill].add(record["id"])
        reason = (
            bad_reason(row_skill, train.loc[record["id"]].statement, target_text)
            if record["method"] == "cot"
            else None
        )
        if reason:
            flagged[row_skill] += 1
            flagged_rows[row_skill].add(record["id"])
            print(record["id"], row_skill, reason) if len(sys.argv) > 2 else None
    for row_skill in sorted(flagged):
        print(
            f"{row_skill}: flagged {flagged[row_skill]}/{total[row_skill]} examples; rows with all examples flagged: {len([row_id for row_id in flagged_rows[row_skill]])} of {len(all_rows[row_skill])}"
        )
