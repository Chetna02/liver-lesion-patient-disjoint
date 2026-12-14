
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# LiTS 2017 training data (volume-*.nii and segmentation-*.nii)
LITS_DIR = Path(os.environ.get("LITS_DIR", ROOT / "data" / "LiTS"))
# the official download is split into volume_pt1 ... volume_pt7
LITS_VOLUME_DIRS = sorted(LITS_DIR.glob("volume_pt*")) or [LITS_DIR]
LITS_MASK_DIR = Path(os.environ.get("LITS_MASK_DIR", LITS_DIR / "segmentations"))

# LiMT (images, masks and limt_labels.json)
LIMT_DIR = Path(os.environ.get("LIMT_DIR", ROOT / "data" / "LiMT"))

# everything is generated: JPEG slices, splits, checkpoints, predictions, results
WORK_DIR = Path(os.environ.get("WORK_DIR", ROOT / "work"))
FIG_DIR = Path(os.environ.get("FIG_DIR", WORK_DIR / "figures"))
LABELS_DIR = WORK_DIR / "labels"

# optional: per-case median liver HU (used only by error_analysis.py)
HU_CSV = os.environ.get("HU_CSV", "")
