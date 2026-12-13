"""Freeze the validation split once. Recipe: sklearn train_test_split(test_size=0.30,
stratify=skill, random_state=20260607, shuffle=True) on train.csv rows read as strings."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import config  # noqa: E402,F401  (puts every src/ subfolder on sys.path)
from config import ROOT  # noqa: E402

import pandas as pd
import sklearn
import hashlib
import json
from sklearn.model_selection import train_test_split

D = ROOT + "/data/"
tr = pd.read_csv(D + "train.csv", dtype=str, keep_default_na=False)
trn, val = train_test_split(tr, test_size=0.30, stratify=tr.skill, random_state=20260607, shuffle=True)
val[["id", "skill"]].sort_values("id").to_csv(D + "val_ids.csv", index=False)
trn[["id", "skill"]].sort_values("id").to_csv(D + "trainpart_ids.csv", index=False)
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
meta = {
    "recipe": "sklearn.model_selection.train_test_split(train.csv, test_size=0.30, stratify=skill, random_state=20260607, shuffle=True); ids sorted before saving",
    "sklearn_version": sklearn.__version__,
    "n_train_csv": len(tr),
    "n_val": len(val),
    "n_trainpart": len(trn),
    "sha256_val_ids": h(D + "val_ids.csv"),
    "sha256_trainpart_ids": h(D + "trainpart_ids.csv"),
    "val_per_skill": val.skill.value_counts().sort_index().to_dict(),
}
json.dump(meta, open(D + "split_meta.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(meta, indent=1, ensure_ascii=False))
