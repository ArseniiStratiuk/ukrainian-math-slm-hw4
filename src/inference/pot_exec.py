"""Tool use: run the model-written Python block and turn the value of `answer` into a string, then append
'Відповідь: <value>' to the text so score.py can score it. The model writes all the logic; this file only executes it
and prints the value. Value -> string: int -> '123'; Fraction -> 'a/b' (or int if denominator 1); Decimal -> plain
decimal without trailing zeros; float -> rounded to 10 decimals, no trailing zeros; str -> as is.
If there is no code / it fails / no `answer`, fall back to the model's own 'Відповідь:' line if any (else no answer).
usage: pot_exec.py IN.jsonl OUT.jsonl
"""

import json
import sys
import re
import subprocess
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

RUNNER = "\nimport sys, json, math, fractions, decimal\nfrom fractions import Fraction\nfrom decimal import Decimal\n# Lenient tool environment: Decimal accepts Fraction/float and mixes with float/Fraction in arithmetic\n# (the model often writes Decimal(Fraction) or Decimal*float, which plain Python rejects). No answer logic here.\n_D=decimal.Decimal\ndef _co(o):\n    if isinstance(o,Fraction): return _D(o.numerator)/_D(o.denominator)\n    if isinstance(o,float): return _D(repr(o))\n    return o\nclass D(_D):\n    def __new__(cls,v=\"0\",context=None): return _D.__new__(cls,_co(v) if isinstance(v,(Fraction,float)) else v,context)\nfor _op in ['add','sub','mul','truediv','floordiv','mod','pow']:\n    for _n in (f'__{_op}__',f'__r{_op}__'):\n        if hasattr(_D,_n):\n            setattr(D,_n,(lambda n: lambda s,o: (lambda r: D(r) if isinstance(r,_D) else r)(getattr(_D,n)(s,_co(o))))(_n))\ndecimal.Decimal=D; Decimal=D\ng={}\ntry:\n    exec(open(sys.argv[1]).read(), g)\nexcept Exception as e:\n    print(json.dumps({\"err\":type(e).__name__})); sys.exit()\nif \"answer\" not in g: print(json.dumps({\"err\":\"no_answer_var\"})); sys.exit()\na=g[\"answer\"]\ndef fmt(a):\n    if isinstance(a,bool): return None\n    if isinstance(a,int): return str(a)\n    if isinstance(a,Fraction): return str(a.numerator) if a.denominator==1 else f\"{a.numerator}/{a.denominator}\"\n    if isinstance(a,_D):\n        s=format(a,'f')\n        if '.' in s: s=s.rstrip('0').rstrip('.')\n        return s if s not in ('-0','') else '0'\n    if isinstance(a,float):\n        if a!=a or a in (float('inf'),float('-inf')): return None\n        s=f\"{round(a,10):.10f}\".rstrip('0').rstrip('.')\n        return s if s!='-0' else '0'\n    if isinstance(a,str): return a.strip()\n    try:\n        import numpy as np\n        if isinstance(a,np.integer): return str(int(a))\n        if isinstance(a,np.floating): return fmt(float(a))\n    except Exception: pass\n    return str(a)\nprint(json.dumps({\"ans\":fmt(a)}))\n"
RF = os.path.join(tempfile.gettempdir(), "pot_runner.py")
open(RF, "w").write(RUNNER)


def code_of(t):
    m = re.findall("```(?:python|py)?\\s*\\n(.*?)```", t, flags=re.S)
    if not m:
        m2 = re.search("```(?:python|py)?\\s*\\n(.*)", t, flags=re.S)
        return m2.group(1) if m2 else None
    return max(m, key=len)


def run(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        fn = f.name
    try:
        r = subprocess.run(
            [sys.executable, "-I", RF, fn],
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
        out = r.stdout.strip().split("\n")[-1] if r.stdout.strip() else ""
        return json.loads(out) if out.startswith("{") else {"err": "crash"}
    except subprocess.TimeoutExpired:
        return {"err": "timeout"}
    finally:
        os.unlink(fn)


def proc(o):
    t = o["text"]
    c = code_of(t)
    res = {"err": "no_code"} if c is None else run(c)
    o = dict(o)
    o["pot"] = res
    a = res.get("ans")
    if a is not None and a != "" and ("\n" not in a):
        o["text"] = t + f"\nВідповідь: {a}"
    return o


if __name__ == "__main__":
    O = [json.loads(l) for l in open(sys.argv[1])]
    with ThreadPoolExecutor(16) as ex:
        R = list(ex.map(proc, O))
    with open(sys.argv[2], "w") as f:
        for r in R:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections

    print(collections.Counter((r["pot"].get("err", "ok") for r in R)))
