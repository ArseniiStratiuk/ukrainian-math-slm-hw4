"""Build prompt files (JSONL: id, messages) for one strategy on one split.
Strategies (one Gemma chat user turn each, no system role):
  cot_ref   : organisers' reference style: Ukrainian chain of thought, ends with 'Відповідь: <число>'.
  cot_fmt   : cot_ref + the canonical answer format rules copied from the Evaluation page.
  zeroshot  : direct answer, no reasoning, + format rules.
  fewshot_chat: same examples as fewshot, given as prior chat turns (v2 after the fewshot failure).
  fewshot   : cot_fmt + 3 solved examples of the same skill from the train part (statement + answer;
              intermediate values from the 'steps' column when present). Examples drawn with a fixed seed.
"""
import pandas as pd, json, sys, random, hashlib
D='/workspace/hw4/data/'
FMT=("Формат відповіді: ціле число без пробілів (1220); десятковий дріб з крапкою і без нулів у кінці (17.7, 3.5); "
     "звичайний дріб у вигляді a/b, нескоротний (9/10). Без одиниць вимірювання і без слів.")
COT="Розв'яжи задачу крок за кроком. В останньому рядку напиши: Відповідь: <число>"
POT=("Розв'яжи задачу, написавши коротку програму на Python. Спочатку подумай, що саме питають у задачі. "
     "Програма має обчислити відповідь і записати її у змінну answer. Для звичайних дробів використовуй fractions.Fraction, "
     "для десяткових дробів використовуй decimal.Decimal (з рядка, наприклад Decimal('3.5')). Не використовуй float. "
     "Відповідь має бути одним числом без одиниць вимірювання. Напиши код в одному блоці ```python ... ```.")
ZS="Розв'яжи задачу. Не пиши пояснень, напиши лише один рядок: Відповідь: <число>"
def load():
    tr=pd.read_csv(D+'train.csv',dtype=str,keep_default_na=False)
    val=set(pd.read_csv(D+'val_ids.csv',dtype=str).id); tp=set(pd.read_csv(D+'trainpart_ids.csv',dtype=str).id)
    return tr[tr.id.isin(val)].copy(), tr[tr.id.isin(tp)].copy()
def example_text(r):
    s=json.loads(r.steps) if r.steps else []
    mid=f"Проміжні результати: {', '.join(map(str,s))}.\n" if s else ""
    return f"Задача: {r.statement}\n{mid}Відповідь: {r.answer}"
def build(strategy, rows, pool):
    out=[]
    for r in rows.itertuples():
        if strategy=='cot_ref': u=f"{COT}\n\nЗадача: {r.statement}"
        elif strategy=='cot_fmt': u=f"{COT}\n{FMT}\n\nЗадача: {r.statement}"
        elif strategy=='zeroshot': u=f"{ZS}\n{FMT}\n\nЗадача: {r.statement}"
        elif strategy=='mix': u=f"Розв'яжи задачу.\n\nЗадача: {r.statement}"   # short prompt for the fine-tuned model
        elif strategy=='pot': u=f"{POT}\n\nЗадача: {r.statement}"
        elif strategy=='pot_ex':
            # pot + 2 same-skill train-part statements with their gold answers (format anchor only; no code shown)
            cand=pool[(pool.skill==r.skill)&(pool.id!=r.id)].sort_values('id')
            rng=random.Random(int(hashlib.md5(r.id.encode()).hexdigest(),16)%(2**32))
            ex=cand.iloc[rng.sample(range(len(cand)),2)]
            exs="\n".join(f"Задача: {e.statement} Відповідь: {e.answer}" for e in ex.itertuples())
            u=f"{POT}\nТак записують відповіді в задачах цього типу:\n{exs}\n\nЗадача: {r.statement}"
        elif strategy=='fewshot':
            cand=pool[(pool.skill==r.skill)&(pool.id!=r.id)].sort_values('id')
            rng=random.Random(int(hashlib.md5(r.id.encode()).hexdigest(),16)%(2**32))
            ex=cand.iloc[rng.sample(range(len(cand)),3)]
            exs="\n\n".join(example_text(e) for e in ex.itertuples())
            u=f"{COT}\n{FMT}\n\nПриклади розв'язаних задач цього типу:\n\n{exs}\n\nЗадача: {r.statement}"
        elif strategy=='fewshot_chat':
            # same 3 examples as 'fewshot', but given as earlier chat turns (user: task, model: answer), so the
            # model does not continue the example list with a new invented problem (failure seen in 'fewshot').
            cand=pool[(pool.skill==r.skill)&(pool.id!=r.id)].sort_values('id')
            rng=random.Random(int(hashlib.md5(r.id.encode()).hexdigest(),16)%(2**32))
            ex=cand.iloc[rng.sample(range(len(cand)),3)]
            msgs=[]
            for e in ex.itertuples():
                msgs.append({'role':'user','content':f"{COT}\n{FMT}\n\nЗадача: {e.statement}"})
                st=json.loads(e.steps) if e.steps else []
                mid=f"Проміжні результати: {', '.join(map(str,st))}.\n" if st else ""
                msgs.append({'role':'assistant','content':f"{mid}Відповідь: {e.answer}"})
            msgs.append({'role':'user','content':f"{COT}\n{FMT}\n\nЗадача: {r.statement}"})
            out.append({'id':r.id,'messages':msgs}); continue
        else: raise ValueError(strategy)
        out.append({'id':r.id,'messages':[{'role':'user','content':u}]})
    return out
if __name__=='__main__':
    strategy,outf=sys.argv[1],sys.argv[2]
    val,tp=load()
    if len(sys.argv)>3 and sys.argv[3]=='test':  # test split; few-shot pool stays train-part only
        val=pd.read_csv(D+'test.csv',dtype=str,keep_default_na=False)
    if len(sys.argv)>3 and sys.argv[3]=='trainpart':  # for self-generated SFT data (pool excludes the row itself)
        val=tp
    if len(sys.argv)>3 and sys.argv[3]=='trainall':   # final retrain on all 1526 train rows (only after recipe is fixed on val)
        val=pd.concat([val,tp])
    with open(outf,'w') as f:
        for o in build(strategy,val,tp): f.write(json.dumps(o,ensure_ascii=False)+'\n')
    print(strategy,len(val),'prompts ->',outf)
