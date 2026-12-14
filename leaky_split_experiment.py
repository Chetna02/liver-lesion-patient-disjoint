"""Leakage control: the same pipeline trained on a slice-wise random split.

Everything except the split matches run_all_experiments.py, so the difference
in ROC-AUC against the patient-disjoint results measures the effect of slice
leakage.

    python leaky_split_experiment.py
"""
import os, sys, json, time
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_recall_curve

from run_all_experiments import build_model, _base_tf, eval_probs, slice_metrics, set_freeze, DEVICE, BATCH
import config

BTC = str(config.WORK_DIR)
IMG = os.path.join(BTC, "images")
meta = pd.read_csv(os.path.join(BTC, "metadata_slices.csv"))
meta["image_path"] = [os.path.join(IMG, f"{v}_slice_{int(z):03d}.jpg") for v, z in zip(meta.volume, meta.slice_idx)]
VOL_MAX = meta.groupby("volume")["slice_idx"].max().to_dict()

# ---- SLICE-WISE (leaky) split: random, stratified by label, NO patient grouping ----
tr, tmp = train_test_split(meta, test_size=0.34, stratify=meta.tumor_present, random_state=0)
va, te = train_test_split(tmp, test_size=0.47, stratify=tmp.tumor_present, random_state=0)
# leakage check: how many patients appear in >1 split (should be approxall of them)
sp = {v: set() for v in meta.volume.unique()}
for name, d in (("tr", tr), ("va", va), ("te", te)):
    for v in d.volume.unique():
        sp[v].add(name)
shared = sum(1 for v in sp if len(sp[v]) > 1)
print(f"split sizes: train={len(tr)} val={len(va)} test={len(te)} | "
      f"patients spanning >1 split: {shared}/{len(sp)}  (this IS the leakage)", flush=True)


class D2D(Dataset):
    def __init__(self, df, train):
        self.df = df.reset_index(drop=True); self.tf = _base_tf(train)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r["image_path"]).convert("RGB")), torch.tensor(float(r["tumor_present"]))


class D25(Dataset):
    def __init__(self, df, train):
        self.df = df.reset_index(drop=True); self.tf = _base_tf(train)
    def __len__(self): return len(self.df)
    def _ch0(self, v, idx):
        idx = int(min(max(idx, 0), VOL_MAX[v]))
        return np.array(Image.open(os.path.join(IMG, f"{v}_slice_{idx:03d}.jpg")).convert("RGB"))[:, :, 0]
    def __getitem__(self, i):
        r = self.df.iloc[i]; v, z = r["volume"], int(r["slice_idx"])
        st = np.stack([self._ch0(v, z - 1), self._ch0(v, z), self._ch0(v, z + 1)], -1)
        return self.tf(Image.fromarray(st)), torch.tensor(float(r["tumor_present"]))


def run(mode, backbone, epochs=10, patience=3):
    DS = D2D if mode == "2d" else D25
    lab = tr.tumor_present.values.astype(int); cw = 1.0 / np.bincount(lab)
    sampler = WeightedRandomSampler(cw[lab], num_samples=len(lab), replacement=True)
    tl = DataLoader(DS(tr, True), batch_size=BATCH, sampler=sampler, num_workers=0, pin_memory=True)
    vl = DataLoader(DS(va, False), batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)
    tel = DataLoader(DS(te, False), batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(backbone)
    pos = float((tr.tumor_present == 1).sum()); neg = float((tr.tumor_present == 0).sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    set_freeze(model, True)
    best_f1, best, noimp = 0.0, None, 0
    t0 = time.time()
    for ep in range(epochs):
        if ep == 3:
            set_freeze(model, False)
        model.train()
        for imgs, lb in tl:
            imgs = imgs.to(DEVICE); lb = lb.to(DEVICE).unsqueeze(1)
            opt.zero_grad(); loss = crit(model(imgs), lb); loss.backward(); opt.step()
        sched.step()
        yv, pv = eval_probs(model, vl)
        vf1 = f1_score(yv, (pv >= 0.5).astype(int), zero_division=0)
        print(f"  [{mode} {backbone}] ep{ep+1}/{epochs} val_f1={vf1:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1; best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; noimp = 0
        else:
            noimp += 1
        if noimp >= patience:
            break
    model.load_state_dict(best)
    yv, pv = eval_probs(model, vl)
    prec, rec, thr = precision_recall_curve(yv, pv)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    t = float(thr[int(np.nanargmax(f1s[:-1]))]) if len(thr) else 0.5
    yt, pt = eval_probs(model, tel)
    sm = slice_metrics(yt, pt, t)
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"==> LEAKY {mode} {backbone}: slice AUC={sm['ROC-AUC']:.4f} F1={sm['F1']:.4f} "
          f"sens={sm['Recall_Sensitivity']:.3f} spec={sm['Specificity']:.3f}", flush=True)
    return sm


if __name__ == "__main__":
    results = {}
    for mode, bb in [("2d", "resnet18"), ("2d", "vit"), ("2d", "swin"), ("2.5d", "swin")]:
        results[f"{mode}_{bb}"] = run(mode, bb)
        json.dump(results, open(os.path.join(BTC, "leaky_split_results.json"), "w"), indent=2)
    print("\n=== LEAKY (slice-wise) vs patient-disjoint slice AUC ===", flush=True)
    pj = {"2d_resnet18": 0.840, "2d_vit": 0.896, "2d_swin": 0.901, "2.5d_swin": 0.913}
    for k, sm in results.items():
        print(f"  {k:14}: leaky {sm['ROC-AUC']:.4f}  vs  patient-disjoint {pj.get(k,'?')}", flush=True)
    print("DONE", flush=True)
