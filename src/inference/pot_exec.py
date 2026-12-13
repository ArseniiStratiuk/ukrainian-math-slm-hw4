"""Tool use: run the model-written Python block and turn the value of `answer` into a string, then append
'Відповідь: <value>' to the text so score.py can score it. The model writes all the logic; this file only executes it
and prints the value. Value -> string: int -> '123'; Fraction -> 'a/b' (or int if denominator 1); Decimal -> plain
decimal without trailing zeros; float -> rounded to 10 decimals, no trailing zeros; str -> as is.
If there is no code / it fails / no `answer`, fall back to the model's own 'Відповідь:' line if any (else no answer).
usage: pot_exec.py IN.jsonl OUT.jsonl"""

import json
import sys
import re
import subprocess
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

RUNNER = r"""
import sys, json, math, fractions, decimal
from fractions import Fraction
from decimal import Decimal
# Lenient tool environment: Decimal accepts Fraction/float and mixes with float/Fraction in arithmetic
# (the model often writes Decimal(Fraction) or Decimal*float, which plain Python rejects). No answer logic here.
_D=decimal.Decimal
def _co(o):
    if isinstance(o,Fraction): return _D(o.numerator)/_D(o.denominator)
    if isinstance(o,float): return _D(repr(o))
    return o
class D(_D):
    def __new__(cls,v="0",context=None): return _D.__new__(cls,_co(v) if isinstance(v,(Fraction,float)) else v,context)
for _op in ['add','sub','mul','truediv','floordiv','mod','pow']:
    for _n in (f'__{_op}__',f'__r{_op}__'):
        if hasattr(_D,_n):
            setattr(D,_n,(lambda n: lambda s,o: (lambda r: D(r) if isinstance(r,_D) else r)(getattr(_D,n)(s,_co(o))))(_n))
decimal.Decimal=D; Decimal=D
g={}
try:
    exec(open(sys.argv[1]).read(), g)
except Exception as e:
    print(json.dumps({"err":type(e).__name__})); sys.exit()
if "answer" not in g: print(json.dumps({"err":"no_answer_var"})); sys.exit()
a=g["answer"]
def fmt(a):
    if isinstance(a,bool): return None
    if isinstance(a,int): return str(a)
    if isinstance(a,Fraction): return str(a.numerator) if a.denominator==1 else f"{a.numerator}/{a.denominator}"
    if isinstance(a,_D):
        s=format(a,'f')
        if '.' in s: s=s.rstrip('0').rstrip('.')
        return s if s not in ('-0','') else '0'
    if isinstance(a,float):
        if a!=a or a in (float('inf'),float('-inf')): return None
        s=f"{round(a,10):.10f}".rstrip('0').rstrip('.')
        return s if s!='-0' else '0'
    if isinstance(a,str): return a.strip()
    try:
        import numpy as np
        if isinstance(a,np.integer): return str(int(a))
        if isinstance(a,np.floating): return fmt(float(a))
    except Exception: pass
    return str(a)
print(json.dumps({"ans":fmt(a)}))
"""
RUNNER_PATH = os.path.join(tempfile.gettempdir(), "pot_runner.py")
open(RUNNER_PATH, "w").write(RUNNER)


# Take the longest python code block from the model text (or an unclosed block at the end).
def code_of(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if not blocks:
        unclosed = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.S)  # unclosed block
        return unclosed.group(1) if unclosed else None
    return max(blocks, key=len)


# Run the code in a separate Python process with a 5 s limit; the runner prints {"ans": ...} or {"err": ...}.
def run(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp_file:
        tmp_file.write(code)
        tmp_path = tmp_file.name
    try:
        completed = subprocess.run(
            [sys.executable, "-I", RUNNER_PATH, tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
        last_line = completed.stdout.strip().split("\n")[-1] if completed.stdout.strip() else ""
        return json.loads(last_line) if last_line.startswith("{") else {"err": "crash"}
    except subprocess.TimeoutExpired:
        return {"err": "timeout"}
    finally:
        os.unlink(tmp_path)


# Execute one model output and append "Відповідь: <value>" so score.py reads the executed value.
def proc(record):
    text = record["text"]
    model_code = code_of(text)
    exec_result = {"err": "no_code"} if model_code is None else run(model_code)
    record = dict(record)
    record["pot"] = exec_result
    answer = exec_result.get("ans")
    if answer is not None and answer != "" and "\n" not in answer:
        record["text"] = text + f"\nВідповідь: {answer}"
    return record


if __name__ == "__main__":
    records = [json.loads(line) for line in open(sys.argv[1])]
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(proc, records))
    with open(sys.argv[2], "w") as out_file:
        for record in results:
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    import collections

    print(collections.Counter(record["pot"].get("err", "ok") for record in results))
