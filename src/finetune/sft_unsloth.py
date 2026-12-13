"""LoRA SFT with Unsloth (fp16, T4). Loss only on the model turn.
usage: python sft_unsloth.py BASE_DIR DATA.jsonl OUT_DIR [--epochs 2] [--lr 2e-4] [--r 16] [--bs 4] [--ga 4] [--maxlen 1024]
DATA.jsonl: {'messages':[{'role':'user',...},{'role':'assistant',...}]} per line.
Writes OUT_DIR/adapter (LoRA) and OUT_DIR/merged (fp16 merged HF model, for GGUF conversion) + train_log.json.
"""

import json
import sys
import time
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("base")
parser.add_argument("data")
parser.add_argument("out")
parser.add_argument("--epochs", type=float, default=2)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--r", type=int, default=16)
parser.add_argument("--bs", type=int, default=4)
parser.add_argument("--ga", type=int, default=4)
parser.add_argument("--maxlen", type=int, default=1024)
parser.add_argument("--seed", type=int, default=3407)
args = parser.parse_args()
import unsloth
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastModel.from_pretrained(
    args.base, max_seq_length=args.maxlen, load_in_4bit=False, dtype=torch.float16, full_finetuning=False
)
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=args.r,
    lora_alpha=args.r,
    lora_dropout=0,
    bias="none",
    random_state=args.seed,
)
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
rows = [json.loads(line) for line in open(args.data)]
texts = [tokenizer.apply_chat_template(row["messages"], tokenize=False).removeprefix("<bos>") for row in rows]
dataset = Dataset.from_dict({"text": texts}).shuffle(seed=args.seed)
train_config = SFTConfig(
    dataset_text_field="text",
    per_device_train_batch_size=args.bs,
    gradient_accumulation_steps=args.ga,
    warmup_ratio=0.05,
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    logging_steps=5,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=args.seed,
    report_to="none",
    output_dir=args.out + "/ckpt",
    save_strategy="no",
    fp16=True,
    bf16=False,
    max_length=args.maxlen,
    dataset_num_proc=1,
)
trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset, args=train_config)
# Compute the loss only on the model answer, not on the prompt.
trainer = train_on_responses_only(
    trainer, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n"
)
start = time.time()
train_output = trainer.train()
train_seconds = time.time() - start
os.makedirs(args.out, exist_ok=True)
model.save_pretrained(args.out + "/adapter")
tokenizer.save_pretrained(args.out + "/adapter")
model.save_pretrained_merged(args.out + "/merged", tokenizer, save_method="merged_16bit")
json.dump(
    {
        "train_s": round(train_seconds, 1),
        "n_rows": len(rows),
        "args": vars(args),
        "metrics": train_output.metrics,
        "log": trainer.state.log_history,
    },
    open(args.out + "/train_log.json", "w"),
    indent=1,
)
print("SFTDONE", args.out, round(train_seconds, 1), train_output.metrics, flush=True)
