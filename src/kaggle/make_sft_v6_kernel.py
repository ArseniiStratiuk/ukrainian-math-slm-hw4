"""Render kaggle/hw4-sft-v6 (v6 = v5 mix with verified N-ROUND programs): run.py = BUNDLE (tar.gz b64 of code, train.csv, split ids, prompts, v3 self-generated outputs) + src/kaggle_sft_v6_driver.py.
Test rows appear only as unlabeled prompts (test*_mix)."""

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
    "src/gen_unsloth_sc.py",
    "src/sft_unsloth.py",
    "src/pot_exec.py",
    "src/build_mix.py",
    "src/score.py",
    "src/make_mix_v6.py",
    "src/round_general.py",
    "src/check_targets.py",
    "prompts/nrh_tp_pot.jsonl",
    "prompts/nrr_tp_pot.jsonl",
    "prompts/nrh_v_pot.jsonl",
    "prompts/nrr_v_pot.jsonl",
    "prompts/valrest_mix.jsonl",
    "runs/sft_v5/sft/tp_mix_v5.jsonl",
    "runs/sft_v5/sft/all_mix_v5.jsonl",
    "runs/sft_v5/out/gemma-3-4b-it__tprat_pot.exec2.jsonl",
    "runs/sft_v5/out/gemma-3-4b-it__tprat_pot.n4t0.7.exec2.jsonl",
    "runs/sft_v5/out/gemma-3-4b-it__vrat_pot.exec2.jsonl",
    "runs/sft_v5/out/gemma-3-4b-it__vrat_pot.n4t0.7.exec2.jsonl",
    "data/train.csv",
    "data/val_ids.csv",
    "data/trainpart_ids.csv",
    "prompts/tprat_pot.jsonl",
    "prompts/tprat_cot.jsonl",
    "prompts/vrat_pot.jsonl",
    "prompts/vrat_cot.jsonl",
    "prompts/trainpart_mix.jsonl",
    "prompts/trainall_mix.jsonl",
    "prompts/val_mix.jsonl",
    "prompts/valw_mix.jsonl",
    "prompts/testa_mix.jsonl",
    "prompts/testb_mix.jsonl",
    "prompts/testw1_mix.jsonl",
    "prompts/testw2_mix.jsonl",
    "sft/choice_greedy_tp.json",
    "outputs/gemma-3-4b-it__trainpart_pot.exec2.jsonl",
    "outputs/gemma-3-4b-it__tpfail_pot.n4t0.7.exec2.jsonl",
    "outputs/gemma-3-4b-it__trainpart_cotsub.jsonl",
    "outputs/gemma-3-4b-it__pot.exec2.jsonl",
    "outputs/gemma-3-4b-it__cot_ref.jsonl",
    "runs/sft_v3/out/gemma-3-4b-it__tphint_pot.exec2.jsonl",
    "runs/sft_v3/out/gemma-3-4b-it__tphint_cot.jsonl",
    "runs/sft_v3/out/gemma-3-4b-it__vhint_pot.exec2.jsonl",
    "runs/sft_v3/out/gemma-3-4b-it__vhint_cot.jsonl",
]
b = io.BytesIO()
with tarfile.open(fileobj=b, mode="w:xz") as t:
    for f in files:
        t.add(src_file(f), arcname=f)
d = f"{H}/kaggle/hw4-sft-v6"
os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(
    'BUNDLE="'
    + base64.b64encode(b.getvalue()).decode()
    + '"\n'
    + open(f"{H}/src/kaggle/kaggle_sft_v6_driver.py").read()
)
json.dump(
    {
        "id": "stratiukarsenii/hw4-sft-v6",
        "title": "hw4-sft-v6",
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
