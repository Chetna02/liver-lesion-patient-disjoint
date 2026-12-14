"""Build case labels and harmonised masks for LiMT.

LiMT masks use separate codes per lesion type (2 is cyst, 3 for metastasis,
4 haemangioma, 6 primary cancer). Two mask sets are written:
  raw_seg_binary : 0 background, 1 liver, 2 any lesion  (same meaning as LiTS)
  raw_seg_typed  : contiguous lesion-type codes 1-5
Case labels are taken from the voxel masks by default.

    python limt_manifest.py
    python limt_manifest.py --labels-from json
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import nibabel as nib
import config


LIMT_ROOT = str(config.LIMT_DIR)
RAW_MASK_DIR = os.path.join(LIMT_ROOT, "masks")
IMAGES_OUT_DIR = os.path.join(LIMT_ROOT, "images_out")
MASKS_OUT_DIR = os.path.join(LIMT_ROOT, "masks_out")
LIMT_LABELS_JSON = os.path.join(LIMT_ROOT, "limt_labels.json")

HARMONIZED_BINARY_DIR = os.path.join(LIMT_ROOT, "raw_seg_binary")
HARMONIZED_TYPED_DIR = os.path.join(LIMT_ROOT, "raw_seg_typed")

LABELS_DIR = str(config.LABELS_DIR)
MANIFEST_CSV = os.path.join(LABELS_DIR, "limt_labels.csv")
PROVENANCE_JSON = os.path.join(LABELS_DIR, "limt_label_provenance.json")

N_CASES = 150
EXPECTED_NORMAL = 50
EXPECTED_DISEASED = 100

# native LiMT voxel code -> lesion type
CODE2TYPE = {2: "liver_cyst", 3: "metastatic_cancer", 4: "hemangioma", 6: "primary_cancer"}
# limt_labels.json lesion_code (filename suffix digit) -> native voxel code
JSONCODE2VOXCODE = {1: 2, 2: 4, 3: 3, 4: 6}
# native voxel code -> contiguous typed code written to raw_seg_typed/
VOXCODE2TYPED = {1: 1, 2: 2, 3: 3, 4: 4, 6: 5}
TYPES = ["liver_cyst", "hemangioma", "primary_cancer", "metastatic_cancer"]


def load_case_index():
    """case_id -> (record, raw segmentation path). limt_labels.json keys are
    limt_001..limt_150 and carry original_img = volume_<n>[_<codes>].nii; the
    matching mask is the same name with volume_ -> segmentation_."""
    lab = json.load(open(LIMT_LABELS_JSON))
    index = {}
    for case_id, rec in lab.items():
        seg_name = rec["original_img"].replace("volume_", "segmentation_")
        index[case_id] = (rec, os.path.join(RAW_MASK_DIR, seg_name))
    return index


def harmonize_case(case_id, raw_seg_path, image_path, force=False):
    """Write LiTS-convention binary and contiguous typed masks for one case.
    Returns (binary_path, typed_path, per-type voxel counts, present codes)."""
    os.makedirs(HARMONIZED_BINARY_DIR, exist_ok=True)
    os.makedirs(HARMONIZED_TYPED_DIR, exist_ok=True)
    bin_path = os.path.join(HARMONIZED_BINARY_DIR, f"{case_id}.nii.gz")
    typed_path = os.path.join(HARMONIZED_TYPED_DIR, f"{case_id}.nii.gz")

    seg = np.asanyarray(nib.load(raw_seg_path).dataobj).astype(np.int16)
    img_nii = nib.load(image_path)
    if seg.shape != img_nii.shape:
        raise ValueError(f"{case_id}: raw mask shape {seg.shape} != image shape "
                         f"{img_nii.shape} -- cannot adopt the image affine")

    present = sorted(int(v) for v in np.unique(seg) if v not in (0, 1))
    unknown = [c for c in present if c not in CODE2TYPE]
    if unknown:
        raise ValueError(f"{case_id}: unrecognised lesion code(s) {unknown} in {raw_seg_path}")

    counts = {CODE2TYPE[c]: int((seg == c).sum()) for c in CODE2TYPE}

    if force or not (os.path.exists(bin_path) and os.path.exists(typed_path)):
        binary = np.zeros_like(seg, dtype=np.uint8)
        binary[seg == 1] = 1
        binary[seg > 1] = 2                      # every lesion type -> LiTS "tumor"
        nib.save(nib.Nifti1Image(binary, affine=img_nii.affine), bin_path)

        typed = np.zeros_like(seg, dtype=np.uint8)
        for src, dst in VOXCODE2TYPED.items():
            typed[seg == src] = dst
        nib.save(nib.Nifti1Image(typed, affine=img_nii.affine), typed_path)

    return bin_path, typed_path, counts, present


def build_manifest(labels_from="voxels", force=False):
    index = load_case_index()
    if len(index) != N_CASES:
        raise ValueError(f"expected {N_CASES} cases in limt_labels.json, got {len(index)}")

    rows, provenance = [], []
    for case_id in sorted(index):
        rec, raw_seg_path = index[case_id]
        image_path = os.path.join(IMAGES_OUT_DIR, f"{case_id}.nii.gz")
        liver_mask_path = os.path.join(MASKS_OUT_DIR, f"{case_id}.nii.gz")
        for p in (raw_seg_path, image_path, liver_mask_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{case_id}: missing {p}")

        bin_path, typed_path, counts, present = harmonize_case(
            case_id, raw_seg_path, image_path, force=force)

        vox_types = {CODE2TYPE[c] for c in present}
        json_types = {CODE2TYPE[JSONCODE2VOXCODE[int(c)]] for c in rec["lesion_codes"]}
        missing_from_label = sorted(vox_types - json_types)   # annotated, not declared
        missing_from_vox = sorted(json_types - vox_types)     # declared, not annotated

        label_types = vox_types if labels_from == "voxels" else json_types
        lesion_voxels = int(sum(counts.values()))
        liver_voxels = int(np.count_nonzero(
            np.asanyarray(nib.load(bin_path).dataobj) >= 1))

        row = {
            "case_id": case_id,
            "image_path": image_path,
            "liver_mask_path": liver_mask_path,
            # harmonised mask: label 2 = any lesion, same as LiTS
            "raw_seg_path": bin_path,
            "raw_seg_typed_path": typed_path,
            "raw_seg_native_path": raw_seg_path,
            "label": int(len(label_types) > 0),
            "tumor_voxel_count": lesion_voxels,
            "liver_voxel_count": liver_voxels,
            "n_lesion_types": len(label_types),
            "label_disagreement": bool(missing_from_label or missing_from_vox),
        }
        for t in TYPES:
            row[f"has_{t}"] = int(t in label_types)
            row[f"nvox_{t}"] = counts[t]
            row[f"json_has_{t}"] = int(t in json_types)
        rows.append(row)

        if missing_from_label or missing_from_vox:
            provenance.append({
                "case_id": case_id,
                "source_file": os.path.basename(raw_seg_path),
                "declared_by_filename": sorted(json_types),
                "annotated_in_voxels": sorted(vox_types),
                "annotated_but_not_declared": missing_from_label,
                "declared_but_not_annotated": missing_from_vox,
            })

    df = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)

    n_dis = int(df["label"].sum())
    n_norm = int((df["label"] == 0).sum())
    print(f"labels ({labels_from}): diseased={n_dis} normal={n_norm} (total={len(df)})", flush=True)
    if labels_from == "voxels":
        assert n_dis == EXPECTED_DISEASED and n_norm == EXPECTED_NORMAL, (
            f"case-count mismatch: got diseased={n_dis} normal={n_norm}, expected "
            f"{EXPECTED_DISEASED}/{EXPECTED_NORMAL} -- investigate before proceeding.")

    print("\nper-type case counts (voxel-derived vs. filename-declared):", flush=True)
    print(f"  {'type':22s} {'voxel':>6s} {'json':>6s} {'delta':>6s}", flush=True)
    for t in TYPES:
        v, j = int(df[f"has_{t}"].sum()), int(df[f"json_has_{t}"].sum())
        print(f"  {t:22s} {v:6d} {j:6d} {v - j:+6d}", flush=True)

    n_dis_lbl = int(df["label_disagreement"].sum())
    contradictions = [p for p in provenance if p["declared_but_not_annotated"]]
    print(f"\nlabel provenance: {n_dis_lbl}/{len(df)} cases disagree with their filename "
          f"label ({len(contradictions)} contradiction(s))", flush=True)
    for p in contradictions:
        print(f"  CONTRADICTION {p['case_id']} ({p['source_file']}): declared "
              f"{p['declared_by_filename']}, annotated {p['annotated_in_voxels']}", flush=True)

    os.makedirs(LABELS_DIR, exist_ok=True)
    df.to_csv(MANIFEST_CSV, index=False)
    json.dump({"labels_from": labels_from,
               "code2type": {str(k): v for k, v in CODE2TYPE.items()},
               "n_disagreements": n_dis_lbl,
               "cases": provenance},
              open(PROVENANCE_JSON, "w"), indent=2)
    print(f"\nwrote {MANIFEST_CSV}", flush=True)
    print(f"wrote {PROVENANCE_JSON}", flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-from", default="voxels", choices=["voxels", "json"],
                    help="ground truth for case labels (default: the voxel annotations)")
    ap.add_argument("--force", action="store_true", help="rewrite harmonized masks")
    args = ap.parse_args()
    build_manifest(labels_from=args.labels_from, force=args.force)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
