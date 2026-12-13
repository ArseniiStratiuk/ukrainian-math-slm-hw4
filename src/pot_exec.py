"""Tool use: run the model-written Python block and turn the value of `answer` into a string, then append
'Відповідь: <value>' to the text so score.py can score it. The model writes all the logic; this file only executes it
and prints the value. Value -> string: int -> '123'; Fraction -> 'a/b' (or int if denominator 1); Decimal -> plain
decimal without trailing zeros; float -> rounded to 10 decimals, no trailing zeros; str -> as is.
If there is no code / it fails / no `answer`, fall back to the model's own 'Відповідь:' line if any (else no answer).
usage: pot_exec.py IN.jsonl OUT.jsonl"""
import json, sys, re, subprocess, os, tempfile
from concurrent.futures import ThreadPoolExecutor
RUNNER=r'''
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
'''
RF=os.path.join(tempfile.gettempdir(),'pot_runner.py'); open(RF,'w').write(RUNNER)
def code_of(t):
    m=re.findall(r'```(?:python|py)?\s*\n(.*?)```',t,flags=re.S)
    if not m:
        m2=re.search(r'```(?:python|py)?\s*\n(.*)',t,flags=re.S)  # unclosed block
        return m2.group(1) if m2 else None
    return max(m,key=len)
def run(code):
    with tempfile.NamedTemporaryFile('w',suffix='.py',delete=False) as f: f.write(code); fn=f.name
    try:
        r=subprocess.run([sys.executable,'-I',RF,fn],capture_output=True,text=True,timeout=5,stdin=subprocess.DEVNULL)
        out=r.stdout.strip().split('\n')[-1] if r.stdout.strip() else ''
        return json.loads(out) if out.startswith('{') else {'err':'crash'}
    except subprocess.TimeoutExpired: return {'err':'timeout'}
    finally: os.unlink(fn)
def proc(o):
    t=o['text']; c=code_of(t); res={'err':'no_code'} if c is None else run(c)
    o=dict(o); o['pot']=res
    a=res.get('ans')
    if a is not None and a!='' and '\n' not in a: o['text']=t+f"\nВідповідь: {a}"
    return o
if __name__=='__main__':
    O=[json.loads(l) for l in open(sys.argv[1])]
    with ThreadPoolExecutor(16) as ex: R=list(ex.map(proc,O))
    with open(sys.argv[2],'w') as f:
        for r in R: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    import collections; print(collections.Counter(r['pot'].get('err','ok') for r in R))
