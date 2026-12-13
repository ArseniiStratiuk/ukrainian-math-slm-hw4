"""Render kaggle/hw4-sft-v3: run.py = BUNDLE (tar.gz b64 of code, train.csv, split ids, prompts, train/val self-generated outputs; NO test labels exist; test.csv only via test_mix prompts) + driver."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT, src_file  # noqa: E402

import tarfile
import io
import base64
import json
import os

H = ROOT
files = [
    "src/config.py",
    "src/gen_unsloth.py",
    "src/sft_unsloth.py",
    "src/pot_exec.py",
    "src/build_mix.py",
    "src/score.py",
    "data/train.csv",
    "data/val_ids.csv",
    "data/trainpart_ids.csv",
    "prompts/tphint_pot.jsonl",
    "prompts/tphint_cot.jsonl",
    "prompts/vhint_pot.jsonl",
    "prompts/vhint_cot.jsonl",
    "prompts/trainpart_mix.jsonl",
    "prompts/trainall_mix.jsonl",
    "prompts/val_mix.jsonl",
    "prompts/test_mix.jsonl",
    "sft/choice_greedy_tp.json",
    "outputs/gemma-3-4b-it__trainpart_pot.exec2.jsonl",
    "outputs/gemma-3-4b-it__tpfail_pot.n4t0.7.exec2.jsonl",
    "outputs/gemma-3-4b-it__trainpart_cotsub.jsonl",
    "outputs/gemma-3-4b-it__pot.exec2.jsonl",
    "outputs/gemma-3-4b-it__cot_ref.jsonl",
]
b = io.BytesIO()
with tarfile.open(fileobj=b, mode="w:gz") as t:
    for f in files:
        t.add(src_file(f), arcname=f)
d = f"{H}/kaggle/hw4-sft-v3"
os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(
    'BUNDLE="'
    + base64.b64encode(b.getvalue()).decode()
    + '"\n'
    + open(f"{H}/src/kaggle/kaggle_sft_driver.py").read()
)
json.dump(
    {
        "id": "stratiukarsenii/hw4-sft-v3",
        "title": "hw4-sft-v3",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": ["google/gemma-3/transformers/gemma-3-4b-it/1"],
    },
    open(f"{d}/kernel-metadata.json", "w"),
    indent=1,
)
print(d, os.path.getsize(f"{d}/run.py"))
