"""Generation with Unsloth (organisers' advice for Gemma 3 on T4: float16 with Unsloth's overflow fixes). Greedy.
usage: python gen_unsloth.py MODEL_DIR OUT_DIR STRAT1,STRAT2,... [--bs 32] [--max_tokens 1024]
writes OUT_DIR/<model>__<strat>.jsonl (+ .timing.json); skips files that already exist (resumable)."""

import json
import sys
import time
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("outdir")
parser.add_argument("strats")
parser.add_argument("--bs", type=int, default=32)
parser.add_argument("--max_tokens", type=int, default=1024)
parser.add_argument("--split", default="val")
parser.add_argument("--n", type=int, default=1)
parser.add_argument("--temp", type=float, default=0.0)
parser.add_argument("--name", default=None)
args = parser.parse_args()
import unsloth
from unsloth import FastModel
import torch

load_start = time.time()
model, tok = FastModel.from_pretrained(
    args.model, max_seq_length=4096, load_in_4bit=False, dtype=torch.float16, full_finetuning=False
)
FastModel.for_inference(model)
tokenizer = getattr(tok, "tokenizer", tok)
tokenizer.padding_side = "left"
load_s = time.time() - load_start
name = args.name or os.path.basename(args.model.rstrip("/"))
for strategy in args.strats.split(","):
    out_path = (
        f"{args.outdir}/{name}__{strategy}.jsonl"
        if args.split == "val"
        else f"{args.outdir}/{name}__{args.split}_{strategy}.jsonl"
    )
    if args.n > 1:
        out_path = out_path.replace(".jsonl", f".n{args.n}t{args.temp}.jsonl")
    if os.path.exists(out_path):
        continue
    prompts = [json.loads(line) for line in open(f"/content/hw4/prompts/{args.split}_{strategy}.jsonl")]
    texts = [
        tokenizer.apply_chat_template(prompt["messages"], tokenize=False, add_generation_prompt=True)
        for prompt in prompts
    ]
    # Sort prompts by length so each batch has similar lengths (less padding, faster).
    order = sorted(range(len(prompts)), key=lambda i: len(texts[i]))
    results = [None] * len(prompts)
    gen_start = time.time()

    def run_batch(batch_rows, batch_start):
        encoded = tokenizer(
            [texts[i] for i in batch_rows], return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with torch.no_grad():
            if args.n > 1 or args.temp > 0:
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_tokens,
                    do_sample=True,
                    temperature=args.temp,
                    top_p=0.95,
                    num_return_sequences=args.n,
                    pad_token_id=tokenizer.pad_token_id,
                )
            else:
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
        # Generated tokens start after the (left-padded) prompt; cut at the first end-of-turn token.
        prompt_len = encoded["input_ids"].shape[1]
        for seq_index in range(len(batch_rows) * args.n):
            out_index = seq_index
            i = batch_rows[seq_index // args.n]
            token_ids = generated[out_index][prompt_len:].tolist()
            eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")}
            n_tokens = len(token_ids)
            finish_reason = "length"
            for pos, token in enumerate(token_ids):
                if token in eos:
                    n_tokens = pos
                    finish_reason = "stop"
                    break
            token_ids = [token for token in token_ids[:n_tokens] if token != tokenizer.pad_token_id]
            rec = {
                "id": prompts[i]["id"],
                "text": tokenizer.decode(token_ids, skip_special_tokens=True),
                "finish_reason": finish_reason,
                "n_out_tokens": len(token_ids),
                "n_prompt_tokens": int(encoded["attention_mask"][seq_index // args.n].sum()),
            }
            if args.n == 1:
                results[i] = rec
            else:
                rec["sample"] = seq_index % args.n
                results[i] = (results[i] or []) + [rec]
        print(
            strategy,
            batch_start + len(batch_rows),
            "/",
            len(prompts),
            round(time.time() - gen_start),
            "s",
            flush=True,
        )

    for batch_start in range(0, len(order), args.bs):
        batch_rows = order[batch_start : batch_start + args.bs]
        try:
            run_batch(batch_rows, batch_start)
        # On out-of-memory, retry the batch one prompt at a time and skip prompts that still do not fit.
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("OOM batch", batch_start, "-> one by one", flush=True)
            for row_index in batch_rows:
                try:
                    run_batch([row_index], batch_start)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print("OOM skip", prompts[row_index]["id"], flush=True)
        with open(out_path + ".part", "w") as part_file:
            for row_result in results:
                for sample_record in (row_result if isinstance(row_result, list) else [row_result]):
                    if sample_record is not None:
                        part_file.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
    gen_s = time.time() - gen_start
    with open(out_path + ".tmp", "w") as out_file:
        for row_result in results:
            for sample_record in (row_result if isinstance(row_result, list) else [row_result]):
                if sample_record is not None:
                    out_file.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
    os.rename(out_path + ".tmp", out_path)
    json.dump(
        {
            "load_s": round(load_s, 1),
            "gen_s": round(gen_s, 1),
            "n": len(prompts),
            "dtype": "float16 (unsloth)",
            "batch_size": args.bs,
            "max_tokens": args.max_tokens,
            "temperature": args.temp,
            "n_samples": args.n,
            "unsloth": unsloth.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "platform": "colab",
        },
        open(out_path + ".timing.json", "w"),
    )
    print("RUNDONE", name, strategy, round(gen_s, 1), flush=True)
print("ALLDONE", name)
