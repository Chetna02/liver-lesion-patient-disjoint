"""Deterministic version of limt_finetune.py (seeded, cuDNN deterministic).

this gives the numbers reported in the paper. Exact values can still differ
across GPUs and driver versions.

    python limt_finetune_seeded.py
"""
import os

# must be set BEFORE torch is imported (limt_finetune imports torch transitively)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")

import random
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import limt_finetune as LF  # noqa: E402

SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:
        print(f"  [warn] use_deterministic_algorithms unavailable: {e}", flush=True)


def main():
    seed_everything(SEED)

    # separate output dir so the unseeded results are kept
    seeded_dir = LF.BTC_DIR / "limt_finetune_seeded"
    seeded_dir.mkdir(parents=True, exist_ok=True)
    LF.OUT_DIR = seeded_dir
    LF.SPLIT_JSON = seeded_dir / "limt_split.json"
    LF.FT_CKPT = seeded_dir / "limt_swin25d_ft.pth"

    # same settings as limt_finetune.py defaults
    args = argparse.Namespace(epochs=20, lr=1e-5, weight_decay=1e-2, patience=5,
                              n_boot=2000, single=False, smoke=False, seed=SEED)

    df = pd.read_csv(LF.LIMT_META_CSV)
    maxslice = df.groupby("volume")["slice_idx"].max().to_dict()

    print(f"[seeded] SEED={SEED}  cuDNN deterministic  -> {seeded_dir}", flush=True)
    LF.run_kfold(df, maxslice, args)

    # compare with the unseeded run, if present
    orig = LF.BTC_DIR / "limt_finetune" / "limt_finetune_kfold.json"
    new = seeded_dir / "limt_finetune_kfold.json"
    if orig.exists() and new.exists():
        o = json.load(open(orig)); n = json.load(open(new))
        print("\n=== seeded vs original (patient AUC) ===", flush=True)
        print(f"  zero-shot : orig {o['zero_shot']['auc']:.4f}  seeded {n['zero_shot']['auc']:.4f}",
              flush=True)
        print(f"  fine-tuned: orig {o['fine_tuned']['auc']:.4f}  seeded {n['fine_tuned']['auc']:.4f}",
              flush=True)
        print(f"  delta AUC : orig {o['delta_patient_auc']:+.4f}  seeded {n['delta_patient_auc']:+.4f}",
              flush=True)
    print("\nSEEDED FINE-TUNE DONE", flush=True)


if __name__ == "__main__":
    main()
