"""LoRA SFT with Unsloth (fp16, T4). Loss only on the model turn.
usage: python sft_unsloth.py BASE_DIR DATA.jsonl OUT_DIR [--epochs 2] [--lr 2e-4] [--r 16] [--bs 4] [--ga 4] [--maxlen 1024]
DATA.jsonl: {'messages':[{'role':'user',...},{'role':'assistant',...}]} per line.
Writes OUT_DIR/adapter (LoRA) and OUT_DIR/merged (fp16 merged HF model, for GGUF conversion) + train_log.json.
"""

import json, sys, time, argparse, os

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=0.0002)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--ga", type=int, default=4)
ap.add_argument("--maxlen", type=int, default=1024)
ap.add_argument("--seed", type=int, default=3407)
a = ap.parse_args()
import unsloth
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

model, tok = FastModel.from_pretrained(
    a.base, max_seq_length=a.maxlen, load_in_4bit=False, dtype=torch.float16, full_finetuning=False
)
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=a.r,
    lora_alpha=a.r,
    lora_dropout=0,
    bias="none",
    random_state=a.seed,
)
tok = get_chat_template(tok, chat_template="gemma-3")
rows = [json.loads(l) for l in open(a.data)]
texts = [tok.apply_chat_template(r["messages"], tokenize=False).removeprefix("<bos>") for r in rows]
ds = Dataset.from_dict({"text": texts}).shuffle(seed=a.seed)
cfg = SFTConfig(
    dataset_text_field="text",
    per_device_train_batch_size=a.bs,
    gradient_accumulation_steps=a.ga,
    warmup_ratio=0.05,
    num_train_epochs=a.epochs,
    learning_rate=a.lr,
    logging_steps=5,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=a.seed,
    report_to="none",
    output_dir=a.out + "/ckpt",
    save_strategy="no",
    fp16=True,
    bf16=False,
    max_length=a.maxlen,
    dataset_num_proc=1,
)
tr = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=cfg)
tr = train_on_responses_only(
    tr, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n"
)
t0 = time.time()
st = tr.train()
dt = time.time() - t0
os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out + "/adapter")
tok.save_pretrained(a.out + "/adapter")
model.save_pretrained_merged(a.out + "/merged", tok, save_method="merged_16bit")
json.dump(
    {
        "train_s": round(dt, 1),
        "n_rows": len(rows),
        "args": vars(a),
        "metrics": st.metrics,
        "log": tr.state.log_history,
    },
    open(a.out + "/train_log.json", "w"),
    indent=1,
)
print("SFTDONE", a.out, round(dt, 1), st.metrics, flush=True)
