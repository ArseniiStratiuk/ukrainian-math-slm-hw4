"""Kaggle 2xT4 driver (hw4-sc-v5wide): samples (4 per problem, T=0.7, max 512 tokens) for the 353 val rows
that v5 did not vote on, with the v5 train-part adapter. Measures voting on all skills.
"""

# Kaggle 2xT4 driver (hw4-sc-v5wide): self-consistency samples (n4, T0.7, max 512, same as v4sc/v5) for the 353 val rows that
# v5 did NOT vote on, with the v5 train-part adapter (kernel_sources hw4-sft-v5). Purpose: measure 'vote on all skills' on val.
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


def sh(c):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, cwd=W)
    print("rc", r.returncode, flush=True)
    return r.returncode


sh("pip install -q unsloth 2>&1 | tail -2; nvidia-smi -L")
A1 = os.path.dirname(glob.glob("/kaggle/input/**/sft_v5_adapter/adapter_config.json", recursive=True)[0])
print("adapter", A1, flush=True)
G = "python src/gen_unsloth_sc.py {A} out mix --split {S} --n 4 --temp 0.7 --bs 4 --max_tokens 512 --name sft_v5"
cmds = [("g_vr1", G.format(A=A1, S="valrest1")), ("g_vr2", G.format(A=A1, S="valrest2"))]
t0 = time.time()
P = [
    subprocess.Popen(
        f"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES={g}; timeout 5400 {c} > logs/{n}.log 2>&1",
        shell=True,
        cwd=W,
    )
    for g, (n, c) in enumerate(cmds)
]
rc = [p.wait() for p in P]
print("stage rc", rc, flush=True)
for n, _ in cmds:
    sh(f"tail -c 1500 logs/{n}.log")
shutil.copytree(W + "/out", "/kaggle/working/out", dirs_exist_ok=True)
shutil.copytree(W + "/logs", "/kaggle/working/logs", dirs_exist_ok=True)
shutil.rmtree(W)
print("KERNEL DONE", round(time.time() - t0), flush=True)
