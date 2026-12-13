"""Kaggle 2xT4 driver (v4sc): self-consistency samples (4 per problem, T=0.7) on the 6 weak skills,
using the v3 adapters from kernel hw4-sft-v3.
"""

# Kaggle 2xT4 driver, self-consistency inference on weak skills (v4sc). Uses the adapters made by kernel hw4-sft-v3 (mounted via kernel_sources).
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


sh(
    'pip install -q unsloth 2>&1 | tail -2; pip list 2>/dev/null | grep -iE "^(torch|transformers|unsloth|trl) "; nvidia-smi -L; find /kaggle/input -maxdepth 4 | head -40'
)
A1 = os.path.dirname(glob.glob("/kaggle/input/**/sft_v3_adapter/adapter_config.json", recursive=True)[0])
A2 = os.path.dirname(glob.glob("/kaggle/input/**/sft_v3all_adapter/adapter_config.json", recursive=True)[0])
print("adapters", A1, A2, flush=True)
G = "python src/gen_unsloth_sc.py {A} out mix --split {S} --n 4 --temp 0.7 --bs 4 --max_tokens 512 --name {N}"
cmds = [
    ("g_val_t1", G.format(A=A1, S="valw", N="sft_v3") + " && " + G.format(A=A2, S="testw1", N="sft_v3all")),
    ("g_t2", G.format(A=A2, S="testw2", N="sft_v3all")),
]
t0 = time.time()
P = [
    subprocess.Popen(
        f"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES={g}; {c} > logs/{n}.log 2>&1",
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
