"""Saliency figure for four LiTS test slices (one per CV fold).

    python cam_figure_lits.py
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cam_swin as CS
from cam_swin import load_model, SwinGradCAM, score_cam, load_25d, RAW_MASK_DIR, META, DEVICE
import config

os.makedirs(config.FIG_DIR, exist_ok=True)
OUT = str(config.FIG_DIR / "cam.png")

# (fold, volume, z): one held-out case per fold
PICKS = [(0, "volume-3", 370), (1, "volume-7", 410),
         (2, "volume-4", 513), (3, "volume-2", 466)]

meta = pd.read_csv(META)
vol_max = meta.groupby("volume")["slice_idx"].max().to_dict()


def body_mask(ct, thr=0.08, dilate=6):
    """Body silhouette from the normalised CT: threshold, fill holes, keep the
    largest connected component, dilate slightly so edge lesions aren't clipped."""
    b = ct > thr
    b = ndi.binary_fill_holes(b)
    lab, n = ndi.label(b)
    if n > 1:
        sizes = ndi.sum(np.ones_like(lab), lab, index=range(1, n + 1))
        b = lab == (int(np.argmax(sizes)) + 1)
    b = ndi.binary_dilation(b, iterations=dilate)
    return b


fig, axes = plt.subplots(len(PICKS), 4, figsize=(11, 2.7 * len(PICKS)))
if len(PICKS) == 1:
    axes = axes[None, :]
for r, (fold, v, z) in enumerate(PICKS):
    model = load_model(fold).to(DEVICE)
    cam = SwinGradCAM(model)
    x = load_25d(v, z, vol_max).to(DEVICE)
    heat, prob = cam(x)
    sc = score_cam(model, x, cam.act)
    cam.close()
    ct = x[0, 1].detach().cpu().numpy()
    ct = (ct - ct.min()) / (ct.max() - ct.min() + 1e-8)
    seg = nib.load(os.path.join(RAW_MASK_DIR, f"segmentation-{v.split('-')[1]}.nii"))
    mslice = (np.asanyarray(seg.dataobj)[:, :, z] == 2).astype(np.float32)
    mt = F.interpolate(torch.from_numpy(mslice)[None, None], size=(224, 224),
                       mode="nearest")[0, 0].numpy()
    bm = body_mask(ct)                        # <-- corner-artifact fix
    heat_m = np.ma.masked_where(~bm, heat)
    sc_m = np.ma.masked_where(~bm, sc)
    for c, (ov, title) in enumerate([(None, f"{v} z={z}\nCT (p={prob:.2f})"),
                                     (heat_m, "Grad-CAM"), (sc_m, "Score-CAM"),
                                     (None, "tumor GT")]):
        ax = axes[r, c]
        ax.imshow(ct, cmap="gray")
        if ov is not None:
            ax.imshow(ov, cmap="jet", alpha=0.45)
        if c == 3:
            ax.contour(mt, levels=[0.5], colors="lime", linewidths=1.2)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved", OUT)
