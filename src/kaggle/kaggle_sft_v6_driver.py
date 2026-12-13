"""Kaggle 2xT4 driver for SFT v6 (bundled by make_sft_v6_kernel.py): v5 data with all rounding targets replaced by
verified Python programs (make_mix_v6.py + round_general.py). Everything else as v5.
"""

import os
import subprocess
import base64
import io
import tarfile
import glob
import time
import shutil

T0 = time.time()
W = "/kaggle/working/hw4"
os.makedirs(W, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:xz").extractall(W)
for f in glob.glob(W + "/src/*.py"):
    s = open(f).read().replace("/content/hw4", W).replace("/workspace/hw4", W)
    open(f, "w").write(s)
for d in ("logs", "out", "sft"):
    os.makedirs(f"{W}/{d}", exist_ok=True)


def sh(c, timeout=None):
    print("$", c, flush=True)
    try:
        r = subprocess.run(c, shell=True, cwd=W, timeout=timeout)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    print("rc", rc, round(time.time() - T0), "s", flush=True)
    return rc


def save():
    for n in ("sft_v6", "sft_v6all"):
        if os.path.isdir(f"/tmp/{n}/adapter"):
            shutil.copytree(f"/tmp/{n}/adapter", f"/kaggle/working/{n}_adapter", dirs_exist_ok=True)
        if os.path.exists(f"/tmp/{n}/train_log.json"):
            shutil.copy(f"/tmp/{n}/train_log.json", f"/kaggle/working/{n}_train_log.json")
    for d in ("out", "logs", "sft"):
        shutil.copytree(f"{W}/{d}", f"/kaggle/working/{d}", dirs_exist_ok=True)


sh(
    'pip install -q unsloth 2>&1 | tail -2; pip list 2>/dev/null | grep -iE "^(torch|transformers|unsloth|trl) "; nvidia-smi -L'
)
M = os.path.dirname(glob.glob("/kaggle/input/**/gemma-3-4b-it/**/config.json", recursive=True)[0])
print("model", M, flush=True)


def par(cmds, timeout):
    P = [
        subprocess.Popen(
            f"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES={g}; ( {c} ) > logs/{n}.log 2>&1",
            shell=True,
            cwd=W,
            start_new_session=True,
        )
        for g, (n, c) in enumerate(cmds)
    ]
    dl = time.time() + timeout
    rc = []
    for p in P:
        try:
            rc.append(p.wait(timeout=max(1, dl - time.time())))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            rc.append("timeout")
    print("stage rc", rc, round(time.time() - T0), "s", flush=True)
    for n, _ in cmds:
        sh(f"tail -c 1500 logs/{n}.log")


G = "python src/gen_unsloth_sc.py {A} out {S} --split {P} --bs {B} --max_tokens {X} --name {N}"
GR = G + ""
SC = G + " --n 4 --temp 0.7"
S8 = G + " --n 8 --temp 0.7"
par(
    [
        (
            f"g_{p}",
            " && ".join(
                (
                    GR.format(A=M, S="pot", P=f"{k}_{p}", B=16, X=768, N="gemma-3-4b-it")
                    + " ; "
                    + S8.format(A=M, S="pot", P=f"{k}_{p}", B=2, X=768, N="gemma-3-4b-it")
                    for k in ("nrh", "nrr")
                )
            ),
        )
        for p in ("tp", "v")
    ],
    timeout=40 * 60,
)
for f in sorted(glob.glob(W + "/out/gemma-3-4b-it__nr*_pot*.jsonl")):
    if ".exec2" not in f:
        sh(f"python src/pot_exec.py {f} {f[:-6]}.exec2.jsonl")
O = "outputs/gemma-3-4b-it__"
R3 = "runs/sft_v3/out/gemma-3-4b-it__"
R5 = "runs/sft_v5/out/gemma-3-4b-it__"
N = "out/gemma-3-4b-it__"
new = lambda p: " ".join((f for f in sorted(glob.glob(f"{W}/{N}nr*_{p}_pot*.exec2.jsonl"))))
TP = f"{O}trainpart_pot.exec2.jsonl {O}tpfail_pot.n4t0.7.exec2.jsonl {R3}tphint_pot.exec2.jsonl {R5}tprat_pot.exec2.jsonl {R5}tprat_pot.n4t0.7.exec2.jsonl"
VA = f"{O}pot.exec2.jsonl {R3}vhint_pot.exec2.jsonl {R5}vrat_pot.exec2.jsonl {R5}vrat_pot.n4t0.7.exec2.jsonl"
sh(
    f"python src/make_mix_v6.py runs/sft_v5/sft/tp_mix_v5.jsonl sft/tp_mix_v6.jsonl --mixprompts prompts/trainpart_mix.jsonl --pot {TP} "
    + new("tp")
)
sh(
    f"python src/make_mix_v6.py runs/sft_v5/sft/all_mix_v5.jsonl sft/all_mix_v6.jsonl --allow_val --mixprompts prompts/trainall_mix.jsonl --pot {TP} {VA} "
    + new("tp")
    + " "
    + new("v")
)
save()
S = "python src/sft_unsloth.py {M} {D} /tmp/{N} --epochs 2 --lr 2e-4 --r 16 --bs 4 --ga 4 --maxlen 1024"
A1 = "/tmp/sft_v6/merged"
A2 = "/tmp/sft_v6all/merged"
wait_all = "for k in $(seq 1 360); do [ -f /tmp/sft_v6all/train_log.json ] && break; sleep 10; done; [ -f /tmp/sft_v6all/train_log.json ]"
par(
    [
        (
            "gpu0",
            "{ "
            + " && ".join(
                [
                    S.format(M=M, D="sft/tp_mix_v6.jsonl", N="sft_v6"),
                    GR.format(A=A1, S="mix", P="val", B=16, X=640, N="sft_v6"),
                    SC.format(A=A1, S="mix", P="valw", B=4, X=512, N="sft_v6"),
                ]
            )
            + "; }; { "
            + wait_all
            + "; } && "
            + " && ".join(
                [
                    GR.format(A=A2, S="mix", P="testa", B=16, X=640, N="sft_v6all"),
                    SC.format(A=A2, S="mix", P="testw1", B=4, X=512, N="sft_v6all"),
                ]
            )
            + "; [ -d "
            + A1
            + " ] && "
            + SC.format(A=A1, S="mix", P="valrest", B=4, X=512, N="sft_v6"),
        ),
        (
            "gpu1",
            " && ".join(
                [
                    S.format(M=M, D="sft/all_mix_v6.jsonl", N="sft_v6all"),
                    GR.format(A=A2, S="mix", P="testb", B=16, X=640, N="sft_v6all"),
                    SC.format(A=A2, S="mix", P="testw2", B=4, X=512, N="sft_v6all"),
                ]
            ),
        ),
    ],
    timeout=int(4.5 * 3600),
)
save()
shutil.rmtree(W, ignore_errors=True)
print("KERNEL DONE", round(time.time() - T0), flush=True)
