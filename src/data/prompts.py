"""Build prompt files (JSONL: id, messages) for one strategy on one split.
Strategies (one Gemma chat user turn each, no system role):
  cot_ref   : organisers' reference style: Ukrainian chain of thought, ends with 'Відповідь: <число>'.
  cot_fmt   : cot_ref + the canonical answer format rules copied from the Evaluation page.
  zeroshot  : direct answer, no reasoning, + format rules.
  fewshot_chat: same examples as fewshot, given as prior chat turns (v2 after the fewshot failure).
  fewshot   : cot_fmt + 3 solved examples of the same skill from the train part (statement + answer;
              intermediate values from the 'steps' column when present). Examples drawn with a fixed seed.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import pandas as pd
import json
import sys
import random
import hashlib

DATA_DIR = ROOT + "/data/"
FMT = (
    "Формат відповіді: ціле число без пробілів (1220); десятковий дріб з крапкою і без нулів у кінці (17.7, 3.5); "
    "звичайний дріб у вигляді a/b, нескоротний (9/10). Без одиниць вимірювання і без слів."
)
COT = "Розв'яжи задачу крок за кроком. В останньому рядку напиши: Відповідь: <число>"
POT = (
    "Розв'яжи задачу, написавши коротку програму на Python. Спочатку подумай, що саме питають у задачі. "
    "Програма має обчислити відповідь і записати її у змінну answer. Для звичайних дробів використовуй fractions.Fraction, "
    "для десяткових дробів використовуй decimal.Decimal (з рядка, наприклад Decimal('3.5')). Не використовуй float. "
    "Відповідь має бути одним числом без одиниць вимірювання. Напиши код в одному блоці ```python ... ```."
)
ZS = "Розв'яжи задачу. Не пиши пояснень, напиши лише один рядок: Відповідь: <число>"


def load():
    train = pd.read_csv(DATA_DIR + "train.csv", dtype=str, keep_default_na=False)
    val_ids = set(pd.read_csv(DATA_DIR + "val_ids.csv", dtype=str).id)
    trainpart_ids = set(pd.read_csv(DATA_DIR + "trainpart_ids.csv", dtype=str).id)
    return train[train.id.isin(val_ids)].copy(), train[train.id.isin(trainpart_ids)].copy()


def example_text(row):
    steps = json.loads(row.steps) if row.steps else []
    intermediate = f"Проміжні результати: {', '.join(map(str,steps))}.\n" if steps else ""
    return f"Задача: {row.statement}\n{intermediate}Відповідь: {row.answer}"


def build(strategy, rows, pool):
    out = []
    for row in rows.itertuples():
        if strategy == "cot_ref":
            user_text = f"{COT}\n\nЗадача: {row.statement}"
        elif strategy == "cot_fmt":
            user_text = f"{COT}\n{FMT}\n\nЗадача: {row.statement}"
        elif strategy == "zeroshot":
            user_text = f"{ZS}\n{FMT}\n\nЗадача: {row.statement}"
        elif strategy == "mix":
            user_text = (
                f"Розв'яжи задачу.\n\nЗадача: {row.statement}"  # short prompt for the fine-tuned model
            )
        elif strategy == "pot":
            user_text = f"{POT}\n\nЗадача: {row.statement}"
        elif strategy == "pot_ex":
            # pot + 2 same-skill train-part statements with their gold answers (format anchor only; no code shown)
            candidates = pool[(pool.skill == row.skill) & (pool.id != row.id)].sort_values("id")
            rng = random.Random(int(hashlib.md5(row.id.encode()).hexdigest(), 16) % (2**32))
            examples = candidates.iloc[rng.sample(range(len(candidates)), 2)]
            examples_text = "\n".join(
                f"Задача: {example.statement} Відповідь: {example.answer}"
                for example in examples.itertuples()
            )
            user_text = f"{POT}\nТак записують відповіді в задачах цього типу:\n{examples_text}\n\nЗадача: {row.statement}"
        elif strategy == "fewshot":
            candidates = pool[(pool.skill == row.skill) & (pool.id != row.id)].sort_values("id")
            rng = random.Random(int(hashlib.md5(row.id.encode()).hexdigest(), 16) % (2**32))
            examples = candidates.iloc[rng.sample(range(len(candidates)), 3)]
            examples_text = "\n\n".join(example_text(example) for example in examples.itertuples())
            user_text = f"{COT}\n{FMT}\n\nПриклади розв'язаних задач цього типу:\n\n{examples_text}\n\nЗадача: {row.statement}"
        elif strategy == "fewshot_chat":
            # same 3 examples as 'fewshot', but given as earlier chat turns (user: task, model: answer), so the
            # model does not continue the example list with a new invented problem (failure seen in 'fewshot').
            candidates = pool[(pool.skill == row.skill) & (pool.id != row.id)].sort_values("id")
            rng = random.Random(int(hashlib.md5(row.id.encode()).hexdigest(), 16) % (2**32))
            examples = candidates.iloc[rng.sample(range(len(candidates)), 3)]
            messages = []
            for example in examples.itertuples():
                messages.append({"role": "user", "content": f"{COT}\n{FMT}\n\nЗадача: {example.statement}"})
                steps = json.loads(example.steps) if example.steps else []
                intermediate = f"Проміжні результати: {', '.join(map(str,steps))}.\n" if steps else ""
                messages.append(
                    {"role": "assistant", "content": f"{intermediate}Відповідь: {example.answer}"}
                )
            messages.append({"role": "user", "content": f"{COT}\n{FMT}\n\nЗадача: {row.statement}"})
            out.append({"id": row.id, "messages": messages})
            continue
        else:
            raise ValueError(strategy)
        out.append({"id": row.id, "messages": [{"role": "user", "content": user_text}]})
    return out


if __name__ == "__main__":
    strategy, out_path = sys.argv[1], sys.argv[2]
    eval_rows, trainpart = load()
    if len(sys.argv) > 3 and sys.argv[3] == "test":  # test split; few-shot pool stays train-part only
        eval_rows = pd.read_csv(DATA_DIR + "test.csv", dtype=str, keep_default_na=False)
    if (
        len(sys.argv) > 3 and sys.argv[3] == "trainpart"
    ):  # for self-generated SFT data (pool excludes the row itself)
        eval_rows = trainpart
    if (
        len(sys.argv) > 3 and sys.argv[3] == "trainall"
    ):  # final retrain on all 1526 train rows (only after recipe is fixed on val)
        eval_rows = pd.concat([eval_rows, trainpart])
    with open(out_path, "w") as out_file:
        for prompt in build(strategy, eval_rows, trainpart):
            out_file.write(json.dumps(prompt, ensure_ascii=False) + "\n")
    print(strategy, len(eval_rows), "prompts ->", out_path)
