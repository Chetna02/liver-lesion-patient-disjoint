"""Slice-level sensitivity of the binary detector per LiMT lesion type.

Reads the out-of-fold predictions from limt_finetune.py; no model is run.

    python limt_lesion_breakdown.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
import config

BTC_DIR = config.WORK_DIR
OOF_CSV = BTC_DIR / "limt_finetune_seeded" / "limt_oof_slice_preds.csv"
OUT_DIR = BTC_DIR / "limt_finetune_seeded"

LESION_ORDER = [  # clinical severity: malignant first
    ("lesion_primary_cancer", "Primary cancer"),
    ("lesion_metastatic_cancer", "Metastasis"),
    ("lesion_hemangioma", "Haemangioma"),
    ("lesion_liver_cyst", "Cyst"),
]


def f1_optimal_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return float(thr[int(np.nanargmax(f1))]) if len(thr) else 0.5


def main():
    if not OOF_CSV.exists():
        raise SystemExit(f"missing {OOF_CSV} -- run limt_finetune.py first "
                         "(it now writes per-slice OOF predictions).")
    df = pd.read_csv(OOF_CSV)
    print(f"loaded {len(df)} slices | tumor-positive {int(df.tumor_present.sum())} "
          f"| liver-bearing {int(df.liver_present.sum())}", flush=True)

    models = {"zero_shot": "zs_prob", "fine_tuned": "ft_prob"}
    thr = {m: f1_optimal_threshold(df.tumor_present.values, df[col].values)
           for m, col in models.items()}
    print("F1-optimal thresholds:", {m: round(t, 3) for m, t in thr.items()}, flush=True)

    # lesion-free slices of NORMAL cases -> reference specificity denominator
    case_lab = df.groupby("volume")["tumor_present"].max()
    normal_cases = set(case_lab[case_lab == 0].index)
    normal_slices = df[df.volume.isin(normal_cases) & (df.liver_present == 1)]

    rows = []
    for col_key, disp in LESION_ORDER:
        sub = df[df[col_key] == 1]
        n_slices = len(sub)
        n_cases = int(sub.volume.nunique())
        row = {"lesion": disp, "n_cases": n_cases, "n_slices": n_slices}
        for m, pcol in models.items():
            sens = float((sub[pcol].values >= thr[m]).mean()) if n_slices else float("nan")
            row[f"sens_{m}"] = sens
        rows.append(row)

    # overall tumor-slice sensitivity + normal-slice specificity
    tumor_slices = df[df.tumor_present == 1]
    overall = {"lesion": "Any lesion (all tumor slices)",
               "n_cases": int(tumor_slices.volume.nunique()),
               "n_slices": int(len(tumor_slices))}
    spec_row = {"lesion": "Normal-case liver slices (specificity)",
                "n_cases": len(normal_cases), "n_slices": int(len(normal_slices))}
    for m, pcol in models.items():
        overall[f"sens_{m}"] = float((tumor_slices[pcol].values >= thr[m]).mean())
        spec_row[f"sens_{m}"] = float((normal_slices[pcol].values < thr[m]).mean())

    table = pd.DataFrame(rows + [overall, spec_row])
    pd.set_option("display.width", 140)
    print("\n=== per-lesion-type slice-level detection (sensitivity) ===", flush=True)
    disp = table.copy()
    for m in models:
        disp[f"sens_{m}"] = (disp[f"sens_{m}"] * 100).round(1)
    disp = disp.rename(columns={"sens_zero_shot": "zero-shot %",
                                "sens_fine_tuned": "fine-tuned %"})
    print(disp.to_string(index=False), flush=True)

    table.to_csv(OUT_DIR / "limt_lesion_breakdown.csv", index=False)
    json.dump({"thresholds": thr, "rows": table.to_dict("records")},
              open(OUT_DIR / "limt_lesion_breakdown.json", "w"), indent=2, default=float)
    print(f"\nsaved -> {OUT_DIR / 'limt_lesion_breakdown.csv'}", flush=True)

    # -- table -----------------------------------
    def pct(x):
        return "--" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x*100:.0f}"
    lines = [
        r"\begin{table}[htbp]",
        r"  \caption{Per-lesion-type detection by the binary tumor detector on LiMT,"
        r" as slice-level sensitivity at the F1-optimal operating point"
        r" (out-of-fold over all 150 cases). The last row is specificity on the"
        r" lesion-free liver slices of the 50 normal cases. Lesion types are ordered"
        r" by clinical severity; slices with multiple types count toward each.}",
        r"  \label{tbl_lesion}",
        r"  \centering",
        r"  \setlength{\tabcolsep}{5pt}",
        r"  \renewcommand{\arraystretch}{1.2}",
        r"  \begin{tabular}{|l|c|c|c|}",
        r"    \hline",
        r"    Lesion type & Cases & Zero-shot & Fine-tuned \\",
        r"    \hline",
    ]
    for col_key, dispn in LESION_ORDER:
        r = table[table.lesion == dispn].iloc[0]
        lines.append(f"    {dispn} & {int(r.n_cases)} & {pct(r.sens_zero_shot)}\\% & "
                     f"\\textbf{{{pct(r.sens_fine_tuned)}\\%}} \\\\")
    lines.append(r"    \hline")
    ov = table[table.lesion.str.startswith("Any")].iloc[0]
    sp = table[table.lesion.str.startswith("Normal")].iloc[0]
    lines.append(f"    Any lesion (sensitivity) & {int(ov.n_cases)} & "
                 f"{pct(ov.sens_zero_shot)}\\% & {pct(ov.sens_fine_tuned)}\\% \\\\")
    lines.append(f"    Normal slices (specificity) & {int(sp.n_cases)} & "
                 f"{pct(sp.sens_zero_shot)}\\% & {pct(sp.sens_fine_tuned)}\\% \\\\")
    lines += [r"    \hline", r"  \end{tabular}", r"\end{table}"]
    (OUT_DIR / "tbl_lesion.tex").write_text("\n".join(lines))
    print(f"saved LaTeX -> {OUT_DIR / 'tbl_lesion.tex'}", flush=True)
    print("LESION BREAKDOWN DONE", flush=True)


if __name__ == "__main__":
    main()
