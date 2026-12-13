"""Score one run locally and write the run card + ledger row.
Extractor (minimal, the only post-processing): take the text after the LAST 'Відповідь:' (case-insensitive),
first line only, strip whitespace, markdown '*' and '$', and trailing punctuation '.,;:!'. Nothing else.
Also reports accuracy_canon with canon() (approved in Phase 2). Diagnostics only (NOT used for the official score): value-equal-but-different-format, comma->dot would match.
usage: python score.py RUN_ID MODEL STRATEGY PROMPTS.jsonl OUTPUTS.jsonl [notes]
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from config import ROOT  # noqa: E402  (config also puts every src/ subfolder on sys.path)

import pandas as pd
import json
import sys
import re
import os
import csv
import datetime
from fractions import Fraction

D = ROOT + "/data/"


def extract(t):
    m = list(re.finditer("відповідь\\s*:", t, flags=re.I))
    if not m:
        return None
    s = t[m[-1].end() :].strip().split("\n")[0]
    s = s.replace("*", "").replace("$", "").strip()
    s = s.rstrip(".,;:! ").strip()
    return s


def canon(p):
    """Deterministic canonicalisation (approved Phase 2): comma->dot, drop spaces / thousand separators inside a number,
    drop trailing zeros and '.0', reduce a/b. Never converts decimal<->fraction (type comes from the model).
    """
    if p is None:
        return None
    s = p.strip().replace("\xa0", " ").replace("\u202f", " ")
    if re.fullmatch("-?\\d{1,3}( \\d{3})+([.,]\\d+)?", s):
        s = s.replace(" ", "")
    if re.fullmatch("-?\\d+,\\d+", s):
        s = s.replace(",", ".")
    if re.fullmatch("-?\\d+(\\.\\d+)?[eE][+-]?\\d+", s):
        import decimal

        s = format(decimal.Decimal(s), "f")
    if re.fullmatch("-?\\d+\\.\\d+", s):
        s = s.rstrip("0").rstrip(".")
        if s in ("", "-"):
            s = "0"
    m = re.fullmatch("(-?\\d+)\\s*/\\s*(\\d+)", s)
    if m and int(m.group(2)) != 0:
        f = Fraction(int(m.group(1)), int(m.group(2)))
        s = f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)
    m = re.fullmatch("-?\\d+", s)
    if m:
        s = str(int(s))
    return s


def val(x):
    try:
        x = x.replace(",", ".").replace(" ", "")
        return Fraction(x)
    except Exception:
        return None


def main(run_id, model, strategy, pf, of, notes=""):
    tr = pd.read_csv(D + "train.csv", dtype=str, keep_default_na=False).set_index("id")
    O = [json.loads(l) for l in open(of)]
    rows = []
    for o in O:
        g = tr.loc[o["id"]]
        p = extract(o["text"])
        ok = p == g.answer
        pc = canon(p)
        okc = pc == g.answer
        vp = val(p) if p is not None else None
        vg = val(g.answer)
        rows.append(
            {
                "id": o["id"],
                "skill": g.skill,
                "gold": g.answer,
                "pred": p,
                "correct": ok,
                "pred_canon": pc,
                "correct_canon": okc,
                "no_answer": p is None,
                "truncated": o["finish_reason"] == "length",
                "value_equal_other_format": not ok and vp is not None and (vp == vg),
                "comma_dot_would_match": not ok and p is not None and (p.replace(",", ".") == g.answer),
                "n_out_tokens": o["n_out_tokens"],
                "empty_output": o["text"].strip() == "",
            }
        )
    df = pd.DataFrame(rows)
    rd = f"{ROOT}/runs/{run_id}"
    os.makedirs(rd, exist_ok=True)
    df.to_csv(f"{rd}/predictions_scored.csv", index=False)
    per = (
        df.groupby("skill")
        .agg(strict=("correct", "mean"), canon=("correct_canon", "mean"), n=("correct", "size"))
        .round(4)
    )
    per.to_csv(f"{rd}/per_skill.csv")
    tim = json.load(open(of + ".timing.json")) if os.path.exists(of + ".timing.json") else {}
    m = {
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
        "timing": tim,
        "prompts": pf,
        "outputs": of,
        "predictions": f"{rd}/predictions_scored.csv",
        "per_skill": f"{rd}/per_skill.csv",
        "notes": notes,
        "scored_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    json.dump(m, open(f"{rd}/metrics.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{rd}/card.md", "w") as f:
        f.write(
            f"# {run_id}\n\nmodel: {model}\nstrategy: {strategy} (definition: {ROOT}/src/prompts.py)\ngeneration: {ROOT}/src/gen_vllm.py, greedy, {json.dumps(tim)}\nextractor: {ROOT}/src/score.py\nsplit: {ROOT}/data/val_ids.csv (458 rows)\nnotes: {notes}\n\n## Metrics\n```\n{json.dumps({k: v for k, v in m.items() if k not in ('timing',)}, indent=1, ensure_ascii=False)}\n```\n\n## Per skill\n```\n{per.to_string()}\n```\n"
        )
    L = ROOT + "/runs/LEDGER.csv"
    new = not os.path.exists(L)
    with open(L, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(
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
        w.writerow(
            [
                run_id,
                model,
                strategy,
                m["accuracy"],
                m["accuracy_canon"],
                m["n_correct"],
                m["n"],
                m["no_answer"],
                m["truncated"],
                m["value_equal_other_format"],
                m["comma_dot_would_match"],
                m["mean_out_tokens"],
                tim.get("gen_s"),
                f"{rd}/card.md",
            ]
        )
    print(
        json.dumps(
            {
                k: m[k]
                for k in [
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
