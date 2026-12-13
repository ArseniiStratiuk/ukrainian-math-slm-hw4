"""Generation with Unsloth (organisers' advice for Gemma 3 on T4: float16 with Unsloth's overflow fixes). Greedy.
usage: python gen_unsloth.py MODEL_DIR OUT_DIR STRAT1,STRAT2,... [--bs 32] [--max_tokens 1024]
writes OUT_DIR/<model>__<strat>.jsonl (+ .timing.json); skips files that already exist (resumable).
"""

import json
import time
import os
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("outdir")
ap.add_argument("strats")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--split", default="val")
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--name", default=None)
a = ap.parse_args()
import unsloth
from unsloth import FastModel
import torch

t0 = time.time()
model, tok = FastModel.from_pretrained(
    a.model, max_seq_length=4096, load_in_4bit=False, dtype=torch.float16, full_finetuning=False
)
FastModel.for_inference(model)
tk = getattr(tok, "tokenizer", tok)
tk.padding_side = "left"
load_s = time.time() - t0
name = a.name or os.path.basename(a.model.rstrip("/"))
for s in a.strats.split(","):
    fn = f"{a.outdir}/{name}__{s}.jsonl" if a.split == "val" else f"{a.outdir}/{name}__{a.split}_{s}.jsonl"
    if a.n > 1:
        fn = fn.replace(".jsonl", f".n{a.n}t{a.temp}.jsonl")
    if os.path.exists(fn):
        continue
    P = [json.loads(l) for l in open(f"/content/hw4/prompts/{a.split}_{s}.jsonl")]
    texts = [tk.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True) for p in P]
    order = sorted(range(len(P)), key=lambda i: len(texts[i]))
    res = [None] * len(P)
    t1 = time.time()

    def run_batch(idx, b):
        enc = tk([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(
            "cuda"
        )
        with torch.no_grad():
            if a.n > 1 or a.temp > 0:
                out = model.generate(
                    **enc,
                    max_new_tokens=a.max_tokens,
                    do_sample=True,
                    temperature=a.temp,
                    top_p=0.95,
                    num_return_sequences=a.n,
                    pad_token_id=tk.pad_token_id,
                )
            else:
                out = model.generate(
                    **enc, max_new_tokens=a.max_tokens, do_sample=False, pad_token_id=tk.pad_token_id
                )
        L = enc["input_ids"].shape[1]
        for jj in range(len(idx) * a.n):
            j = jj
            i = idx[jj // a.n]
            ids = out[j][L:].tolist()
            eos = {tk.eos_token_id, tk.convert_tokens_to_ids("<end_of_turn>")}
            n = len(ids)
            fin = "length"
            for k, t in enumerate(ids):
                if t in eos:
                    n = k
                    fin = "stop"
                    break
            ids = [t for t in ids[:n] if t != tk.pad_token_id]
            rec = {
                "id": P[i]["id"],
                "text": tk.decode(ids, skip_special_tokens=True),
                "finish_reason": fin,
                "n_out_tokens": len(ids),
                "n_prompt_tokens": int(enc["attention_mask"][jj // a.n].sum()),
            }
            if a.n == 1:
                res[i] = rec
            else:
                rec["sample"] = jj % a.n
                res[i] = (res[i] or []) + [rec]
        print(s, b + len(idx), "/", len(P), round(time.time() - t1), "s", flush=True)

    for b in range(0, len(order), a.bs):
        idx = order[b : b + a.bs]
        try:
            run_batch(idx, b)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("OOM batch", b, "-> one by one", flush=True)
            for i1_ in idx:
                try:
                    run_batch([i1_], b)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print("OOM skip", P[i1_]["id"], flush=True)
        with open(fn + ".part", "w") as f_:
            for r in res:
                for x in r if isinstance(r, list) else [r]:
                    if x is not None:
                        f_.write(json.dumps(x, ensure_ascii=False) + "\n")
    gen_s = time.time() - t1
    with open(fn + ".tmp", "w") as f:
        for r in res:
            for x in r if isinstance(r, list) else [r]:
                if x is not None:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.rename(fn + ".tmp", fn)
    json.dump(
        {
            "load_s": round(load_s, 1),
            "gen_s": round(gen_s, 1),
            "n": len(P),
            "dtype": "float16 (unsloth)",
            "batch_size": a.bs,
            "max_tokens": a.max_tokens,
            "temperature": a.temp,
            "n_samples": a.n,
            "unsloth": unsloth.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "platform": "colab",
        },
        open(fn + ".timing.json", "w"),
    )
    print("RUNDONE", name, s, round(gen_s, 1), flush=True)
print("ALLDONE", name)
