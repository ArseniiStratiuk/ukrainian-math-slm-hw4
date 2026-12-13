"""Score one run locally and write the run card + ledger row.
Extractor (minimal, the only post-processing): take the text after the LAST 'Відповідь:' (case-insensitive),
first line only, strip whitespace, markdown '*' and '$', and trailing punctuation '.,;:!'. Nothing else.
Also reports accuracy_canon with canon() (approved in Phase 2). Diagnostics only (NOT used for the official score): value-equal-but-different-format, comma->dot would match.
usage: python score.py RUN_ID MODEL STRATEGY PROMPTS.jsonl OUTPUTS.jsonl [notes]"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import pandas as pd
import json
import sys
import re
import os
import csv
import datetime
from fractions import Fraction

DATA_DIR = ROOT + "/data/"


# Answer = text after the LAST "Відповідь:", first line only, without markdown and trailing punctuation.
def extract(text):
    matches = list(re.finditer(r"відповідь\s*:", text, flags=re.I))
    if not matches:
        return None
    answer = text[matches[-1].end() :].strip().split("\n")[0]
    answer = answer.replace("*", "").replace("$", "").strip()
    answer = answer.rstrip(".,;:! ").strip()
    return answer


def canon(raw):
    """Deterministic canonicalisation (approved Phase 2): comma->dot, drop spaces / thousand separators inside a number,
    drop trailing zeros and '.0', reduce a/b. Never converts decimal<->fraction (type comes from the model).
    """
    if raw is None:
        return None
    text = raw.strip().replace("\u00a0", " ").replace("\u202f", " ")
    if re.fullmatch(r"-?\d{1,3}( \d{3})+([.,]\d+)?", text):
        text = text.replace(" ", "")
    if re.fullmatch(r"-?\d+,\d+", text):
        text = text.replace(",", ".")
    if re.fullmatch(
        r"-?\d+(\.\d+)?[eE][+-]?\d+", text
    ):  # scientific notation -> plain decimal (same value, same type)
        import decimal

        text = format(decimal.Decimal(text), "f")
    if re.fullmatch(r"-?\d+\.\d+", text):
        text = text.rstrip("0").rstrip(".")
        if text in ("", "-"):
            text = "0"
    match = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", text)
    if match and int(match.group(2)) != 0:
        frac = Fraction(int(match.group(1)), int(match.group(2)))
        text = f"{frac.numerator}/{frac.denominator}" if frac.denominator != 1 else str(frac.numerator)
    match = re.fullmatch(r"-?\d+", text)
    if match:
        text = str(int(text))
    return text


def val(text):
    try:
        text = text.replace(",", ".").replace(" ", "")
        return Fraction(text)
    except Exception:
        return None


def main(run_id, model, strategy, prompts_file, outputs_file, notes=""):
    train = pd.read_csv(DATA_DIR + "train.csv", dtype=str, keep_default_na=False).set_index("id")
    outputs = [json.loads(line) for line in open(outputs_file)]
    rows = []
    for output in outputs:
        gold_row = train.loc[output["id"]]
        pred = extract(output["text"])
        correct = pred == gold_row.answer
        pred_canon = canon(pred)
        correct_canon = pred_canon == gold_row.answer
        pred_value = val(pred) if pred is not None else None
        gold_value = val(gold_row.answer)
        rows.append(
            {
                "id": output["id"],
                "skill": gold_row.skill,
                "gold": gold_row.answer,
                "pred": pred,
                "correct": correct,
                "pred_canon": pred_canon,
                "correct_canon": correct_canon,
                "no_answer": pred is None,
                "truncated": output["finish_reason"] == "length",
                "value_equal_other_format": (not correct)
                and pred_value is not None
                and pred_value == gold_value,
                "comma_dot_would_match": (not correct)
                and pred is not None
                and pred.replace(",", ".") == gold_row.answer,
                "n_out_tokens": output["n_out_tokens"],
                "empty_output": output["text"].strip() == "",
            }
        )
    df = pd.DataFrame(rows)
    run_dir = f"{ROOT}/runs/{run_id}"
    os.makedirs(run_dir, exist_ok=True)
    df.to_csv(f"{run_dir}/predictions_scored.csv", index=False)
    per_skill = (
        df.groupby("skill")
        .agg(strict=("correct", "mean"), canon=("correct_canon", "mean"), n=("correct", "size"))
        .round(4)
    )
    per_skill.to_csv(f"{run_dir}/per_skill.csv")
    timing = (
        json.load(open(outputs_file + ".timing.json"))
        if os.path.exists(outputs_file + ".timing.json")
        else {}
    )
    metrics = {
        "run_id": run_id,
        "model": model,
        "strategy": strategy,
        "split": "val (data/val_ids.csv, 458 rows)",
        "accuracy": round(df.correct.mean(), 4),
        "n_correct": int(df.correct.sum()),
        "accuracy_canon": round(df.correct_canon.mean(), 4),
        "n_correct_canon": int(df.correct_canon.sum()),
        "n": len(df),
        "no_answer": int(df.no_answer.sum()),
        "truncated": int(df.truncated.sum()),
        "empty_output": int(df.empty_output.sum()),
        "value_equal_other_format": int(df.value_equal_other_format.sum()),
        "comma_dot_would_match": int(df.comma_dot_would_match.sum()),
        "mean_out_tokens": round(df.n_out_tokens.mean(), 1),
        "timing": timing,
        "prompts": prompts_file,
        "outputs": outputs_file,
        "predictions": f"{run_dir}/predictions_scored.csv",
        "per_skill": f"{run_dir}/per_skill.csv",
        "notes": notes,
        "scored_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    json.dump(metrics, open(f"{run_dir}/metrics.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{run_dir}/card.md", "w") as out_file:
        out_file.write(
            f"# {run_id}\n\nmodel: {model}\nstrategy: {strategy} (definition: src/prompts.py)\n"
            f"generation: src/gen_vllm.py, greedy, {json.dumps(timing)}\nextractor: src/score.py\n"
            f"split: data/val_ids.csv (458 rows)\nnotes: {notes}\n\n## Metrics\n```\n{json.dumps({key:value for key,value in metrics.items() if key not in ('timing',)},indent=1,ensure_ascii=False)}\n```\n\n## Per skill\n```\n{per_skill.to_string()}\n```\n"
        )
    ledger_path = ROOT + "/runs/LEDGER.csv"
    new_ledger = not os.path.exists(ledger_path)
    with open(ledger_path, "a", newline="") as out_file:
        writer = csv.writer(out_file)
        if new_ledger:
            writer.writerow(
                [
                    "run_id",
                    "model",
                    "strategy",
                    "accuracy",
                    "accuracy_canon",
                    "n_correct",
                    "n",
                    "no_answer",
                    "truncated",
                    "value_equal_other_format",
                    "comma_dot_would_match",
                    "mean_out_tokens",
                    "gen_s",
                    "card",
                ]
            )
        writer.writerow(
            [
                run_id,
                model,
                strategy,
                metrics["accuracy"],
                metrics["accuracy_canon"],
                metrics["n_correct"],
                metrics["n"],
                metrics["no_answer"],
                metrics["truncated"],
                metrics["value_equal_other_format"],
                metrics["comma_dot_would_match"],
                metrics["mean_out_tokens"],
                timing.get("gen_s"),
                f"{run_dir}/card.md",
            ]
        )
    print(
        json.dumps(
            {
                key: metrics[key]
                for key in [
                    "run_id",
                    "accuracy",
                    "accuracy_canon",
                    "n_correct",
                    "no_answer",
                    "truncated",
                    "empty_output",
                    "value_equal_other_format",
                    "comma_dot_would_match",
                    "mean_out_tokens",
                ]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
