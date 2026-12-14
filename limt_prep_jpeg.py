"""Encode LiMT slices with exactly the LiTS encoding.

The windowing and channel-stacking functions are imported from
prep_patientsplit.py so the two datasets go through identical preprocessing.
limt_manifest.py shud run  first.

    python limt_prep_jpeg.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm

from prep_patientsplit import to_nchan, save_jpg, dicom_windows  # noqa: E402
import config

LIMT_ROOT = config.LIMT_DIR
IMAGES_DIR = LIMT_ROOT / "images_out"
BINARY_MASK_DIR = LIMT_ROOT / "raw_seg_binary"
TYPED_MASK_DIR = LIMT_ROOT / "raw_seg_typed"

BTC_DIR = config.WORK_DIR
LIMT_IMG_DIR = BTC_DIR / "limt_images"
LIMT_META_CSV = BTC_DIR / "limt_metadata_slices.csv"

# raw_seg_typed codes -> column names (must match limt_manifest.VOXCODE2TYPED)
TYPED2NAME = {2: "liver_cyst", 3: "metastatic_cancer", 4: "hemangioma", 5: "primary_cancer"}
N_CASES = 150


def extract(limit=None, force=False):
    LIMT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    cases = sorted(p.stem.replace(".nii", "") for p in IMAGES_DIR.glob("limt_*.nii.gz"))
    if len(cases) != N_CASES:
        raise SystemExit(f"expected {N_CASES} LiMT volumes in {IMAGES_DIR}, found {len(cases)}")
    if limit:
        cases = cases[:limit]

    missing = [c for c in cases if not (BINARY_MASK_DIR / f"{c}.nii.gz").exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} harmonized mask(s) missing (e.g. {missing[:3]}).\n"
            f"Run classification/limt_manifest.py first -- it writes {BINARY_MASK_DIR}.")

    records = []
    for case in tqdm(cases, desc="LiMT extract"):
        img = np.asanyarray(nib.load(str(IMAGES_DIR / f"{case}.nii.gz")).dataobj).astype(np.float32)
        binm = np.asanyarray(nib.load(str(BINARY_MASK_DIR / f"{case}.nii.gz")).dataobj)
        typed = np.asanyarray(nib.load(str(TYPED_MASK_DIR / f"{case}.nii.gz")).dataobj)
        if img.shape != binm.shape or img.shape != typed.shape:
            raise ValueError(f"{case}: shape mismatch img{img.shape} bin{binm.shape} typed{typed.shape}")

        for s in range(img.shape[2]):
            msl, tsl = binm[:, :, s], typed[:, :, s]
            # identical rule to prep_patientsplit.py, now meaning "any lesion type"
            tumor = int(2 in np.unique(msl))
            out_name = f"{case}_slice_{s:03d}.jpg"
            out_path = LIMT_IMG_DIR / out_name
            if force or not out_path.exists():
                rgb = to_nchan(img[:, :, s],
                               [dicom_windows["liver"], dicom_windows["custom"]])
                save_jpg(rgb, out_path)

            rec = {"volume": case, "slice_idx": s, "image_path": str(out_path),
                   "tumor_present": tumor, "liver_present": int((msl >= 1).any())}
            for code, name in TYPED2NAME.items():
                rec[f"lesion_{name}"] = int((tsl == code).any())
            records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(LIMT_META_CSV, index=False)

    print(f"\nextracted {len(df)} slices from {df.volume.nunique()} volumes", flush=True)
    print(f"  tumor-positive slices : {int(df.tumor_present.sum())} "
          f"({df.tumor_present.mean():.1%})", flush=True)
    print(f"  liver-bearing slices  : {int(df.liver_present.sum())}", flush=True)
    vol = df.groupby("volume")["tumor_present"].max()
    print(f"  case level            : {int((vol == 1).sum())} diseased / "
          f"{int((vol == 0).sum())} normal", flush=True)
    print("\n  per-type positive slices:", flush=True)
    for name in TYPED2NAME.values():
        col = f"lesion_{name}"
        ncase = int(df.groupby('volume')[col].max().sum())
        print(f"    {name:20s} {int(df[col].sum()):5d} slices in {ncase:3d} cases", flush=True)
    print(f"\nwrote {LIMT_META_CSV}", flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="first N volumes only (smoke)")
    ap.add_argument("--force", action="store_true", help="re-encode existing JPGs")
    args = ap.parse_args()
    extract(limit=args.limit, force=args.force)
    print("\nLIMT PREP DONE", flush=True)


if __name__ == "__main__":
    main()
