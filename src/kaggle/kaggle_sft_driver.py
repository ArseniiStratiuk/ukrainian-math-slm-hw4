"""Kaggle 2xT4 driver for SFT v3 (bundled by src/kaggle/make_sft_kernel.py): hint-guided generation,
builds the v3 training data, trains the train-part twin and the all-train model, predicts val and test.
"""

import os
import subprocess
import base64
import io
import tarfile
import glob
import time
import shutil

W = "/kaggle/working/hw4"
os.makedirs(W, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall(W)
for f in glob.glob(W + "/src/*.py"):
    s = open(f).read().replace("/content/hw4", W).replace("/workspace/hw4", W)
    open(f, "w").write(s)
os.makedirs(W + "/logs", exist_ok=True)
os.makedirs(W + "/out", exist_ok=True)
os.makedirs(W + "/sft", exist_ok=True)


def sh(c):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, cwd=W)
    print("rc", r.returncode, flush=True)
    return r.returncode


sh(
    'pip install -q unsloth 2>&1 | tail -2; pip list 2>/dev/null | grep -iE "^(torch|transformers|unsloth|trl) "; nvidia-smi -L'
)
M = os.path.dirname(glob.glob("/kaggle/input/**/gemma-3-4b-it/**/config.json", recursive=True)[0])
print("model", M, flush=True)


def par(cmds):
    P = [
        subprocess.Popen(f"export CUDA_VISIBLE_DEVICES={g}; {c} > logs/{n}.log 2>&1", shell=True, cwd=W)
        for g, (n, c) in enumerate(cmds)
    ]
    rc = [p.wait() for p in P]
    print("stage rc", rc, flush=True)
    for n, _ in cmds:
        sh(f"tail -c 1500 logs/{n}.log")


G = f"python src/gen_unsloth.py {M} out"
t0 = time.time()
par(
    [
        ("g_tphint", f"{G} pot,cot --split tphint --bs 16 --max_tokens 768 --name gemma-3-4b-it"),
        ("g_vhint", f"{G} pot,cot --split vhint --bs 16 --max_tokens 768 --name gemma-3-4b-it"),
    ]
)
for s in ("tphint", "vhint"):
    sh(f"python src/pot_exec.py out/gemma-3-4b-it__{s}_pot.jsonl out/gemma-3-4b-it__{s}_pot.exec2.jsonl")
O = "outputs/gemma-3-4b-it__"
sh(
    f"python src/build_mix.py sft/tp_mix_v3.jsonl --choice sft/choice_greedy_tp.json --pot {O}trainpart_pot.exec2.jsonl {O}tpfail_pot.n4t0.7.exec2.jsonl --cot {O}trainpart_cotsub.jsonl --hintpot out/gemma-3-4b-it__tphint_pot.exec2.jsonl --hintcot out/gemma-3-4b-it__tphint_cot.jsonl"
)
sh(
    f"python src/build_mix.py sft/all_mix_v3.jsonl --allow_val --mixprompts prompts/trainall_mix.jsonl --choice sft/choice_greedy_tp.json --pot {O}trainpart_pot.exec2.jsonl {O}tpfail_pot.n4t0.7.exec2.jsonl {O}pot.exec2.jsonl --cot {O}trainpart_cotsub.jsonl {O}cot_ref.jsonl --hintpot out/gemma-3-4b-it__tphint_pot.exec2.jsonl out/gemma-3-4b-it__vhint_pot.exec2.jsonl --hintcot out/gemma-3-4b-it__tphint_cot.jsonl out/gemma-3-4b-it__vhint_cot.jsonl"
)
S = "python src/sft_unsloth.py {M} {D} /tmp/{N} --epochs 2 --lr 2e-4 --r 16 --bs 4 --ga 4 --maxlen 1024"
par(
    [
        (
            "sft_v3",
            S.format(M=M, D="sft/tp_mix_v3.jsonl", N="sft_v3")
            + f" && python src/gen_unsloth.py /tmp/sft_v3/merged out mix --split val --bs 16 --max_tokens 640 --name sft_v3",
        ),
        (
            "sft_v3all",
            S.format(M=M, D="sft/all_mix_v3.jsonl", N="sft_v3all")
            + f" && python src/gen_unsloth.py /tmp/sft_v3all/merged out mix --split test --bs 16 --max_tokens 640 --name sft_v3all",
        ),
    ]
)
for n in ("sft_v3", "sft_v3all"):
    if os.path.isdir(f"/tmp/{n}/adapter"):
        shutil.copytree(f"/tmp/{n}/adapter", f"/kaggle/working/{n}_adapter")
    if os.path.exists(f"/tmp/{n}/train_log.json"):
        shutil.copy(f"/tmp/{n}/train_log.json", f"/kaggle/working/{n}_train_log.json")
shutil.copytree(W + "/out", "/kaggle/working/out", dirs_exist_ok=True)
shutil.copytree(W + "/logs", "/kaggle/working/logs", dirs_exist_ok=True)
shutil.copytree(W + "/sft", "/kaggle/working/sft", dirs_exist_ok=True)
shutil.rmtree(W)
print("KERNEL DONE", round(time.time() - t0), flush=True)
