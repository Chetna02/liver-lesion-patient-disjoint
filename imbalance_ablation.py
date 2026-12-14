"""2x2 ablation of the class-imbalance handling (ResNet-18, fold-0 split).

    Baseline  random sampling   + unweighted BCE
    A         weighted sampler  + unweighted BCE
    B         random sampling   + weighted BCE
    C         weighted sampler  + weighted BCE   (used in all other runs)

    python imbalance_ablation.py
    python imbalance_ablation.py --mode 2d
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import math
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, precision_recall_curve

import run_all_experiments as R  # noqa: E402
import config

# point run_all_experiments at the working directory
R.OUT_DIR = config.WORK_DIR
R.IMG_DIR = R.OUT_DIR / "images"
R.META_CSV = R.OUT_DIR / "metadata_slices.csv"
R.TRAIN_CSV = R.OUT_DIR / "train_slices.csv"
R.VAL_CSV = R.OUT_DIR / "val_slices.csv"
R.TEST_CSV = R.OUT_DIR / "test_slices.csv"

from run_all_experiments import (  # noqa: E402
    build_model, set_freeze, eval_probs, slice_metrics, patient_metrics, BATCH, DEVICE,
    Tumor2D, Tumor25D,
)

OUT = R.OUT_DIR / "explainability" / "imbalance_ablation"
SEED = 42
CONFIGS = [("Baseline", False, False), ("A", True, False),
           ("B", False, True), ("C", True, True)]


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def build_loaders(mode, use_sampler):
    train_df = pd.read_csv(R.TRAIN_CSV)
    val_df = pd.read_csv(R.VAL_CSV)
    test_df = pd.read_csv(R.TEST_CSV)
    DS = Tumor2D if mode == "2d" else Tumor25D
    tr, va, te = DS(train_df, True), DS(val_df, False), DS(test_df, False)
    if use_sampler:
        lab = train_df.tumor_present.values.astype(int)
        cw = 1.0 / np.bincount(lab)
        sampler = WeightedRandomSampler(cw[lab], num_samples=len(lab), replacement=True)
        tl = DataLoader(tr, batch_size=BATCH, sampler=sampler, num_workers=0, pin_memory=True)
    else:
        tl = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=True)
    vl = DataLoader(va, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)
    tel = DataLoader(te, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)
    return train_df, val_df, test_df, tl, vl, tel


def train_eval(name, use_sampler, use_wloss, mode="2.5d", epochs=30, smoke=False):
    seed_everything(SEED)                                   # identical init per config
    train_df, val_df, test_df, tl, vl, tel = build_loaders(mode, use_sampler)
    model = build_model("resnet18")
    pos = float((train_df.tumor_present == 1).sum())
    neg = float((train_df.tumor_present == 0).sum())
    pw = torch.tensor([neg / pos if use_wloss else 1.0], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-2)
    ep = 1 if smoke else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ep)
    freeze_epochs, patience = 3, 6
    set_freeze(model, True)

    best_f1, best_state, no_improve = -1.0, None, 0
    for epoch in range(ep):
        if epoch == freeze_epochs:
            set_freeze(model, False)
        model.train()
        for imgs, lb in tl:
            imgs, lb = imgs.to(DEVICE), lb.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lb)
            loss.backward(); optimizer.step()
            if smoke:
                break
        scheduler.step()
        yv, pv = eval_probs(model, vl)
        vf1 = f1_score(yv, (pv >= 0.5).astype(int), zero_division=0)
        print(f"  [{name}] ep{epoch+1}/{ep} val_f1={vf1:.4f}", flush=True)
        if vf1 > best_f1 + 1e-6:
            best_f1, no_improve = vf1, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{name}] early stop ep{epoch+1}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # F1-optimal threshold on val, then evaluate the test split (paper's protocol)
    yv, pv = eval_probs(model, vl)
    prec, rec, thrs = precision_recall_curve(yv, pv)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    thr = float(thrs[int(np.nanargmax(f1s))]) if len(thrs) else 0.5
    yt, pt = eval_probs(model, tel)
    sm = slice_metrics(yt, pt, thr)
    pm, _ = patient_metrics(test_df, pt, thr)
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {"config": name, "sampler": use_sampler, "weighted_loss": use_wloss,
            "pos_weight": float(pw.item()), "threshold": thr,
            "slice_AUC": sm["ROC-AUC"], "slice_F1": sm["F1"],
            "slice_precision": sm["Precision"], "slice_recall": sm["Recall_Sensitivity"],
            "slice_specificity": sm["Specificity"],
            "patient_AUC": pm["ROC-AUC"], "patient_F1": pm["F1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--mode", default="2.5d", choices=["2d", "2.5d"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    R.VOL_MAXSLICE = R.build_volume_maxslice()              # needed by Tumor25D
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name, samp, wl in CONFIGS:
        print(f"\n=== config {name}: sampler={samp} weighted_loss={wl} ===", flush=True)
        r = train_eval(name, samp, wl, mode=args.mode, epochs=args.epochs, smoke=args.smoke)
        results.append(r)
        json.dump(results, open(OUT / "imbalance_ablation.json", "w"), indent=2, default=float)
        print(f"  -> slice AUC={r['slice_AUC']:.4f} P={r['slice_precision']:.3f} "
              f"R={r['slice_recall']:.3f} F1={r['slice_F1']:.3f} | patient AUC={r['patient_AUC']:.4f}",
              flush=True)

    print("\n=== IMBALANCE 2x2 (ResNet-18, {}) ===".format(args.mode), flush=True)
    print(f"  {'cfg':9s} {'sampler':7s} {'wLoss':6s} {'sAUC':6s} {'P':6s} {'R':6s} "
          f"{'F1':6s} {'pAUC':6s}", flush=True)
    for r in results:
        print(f"  {r['config']:9s} {str(r['sampler']):7s} {str(r['weighted_loss']):6s} "
              f"{r['slice_AUC']:.3f}  {r['slice_precision']:.3f}  {r['slice_recall']:.3f}  "
              f"{r['slice_F1']:.3f}  {r['patient_AUC']:.3f}", flush=True)
    print("IMBALANCE ABLATION DONE", flush=True)


if __name__ == "__main__":
    main()
