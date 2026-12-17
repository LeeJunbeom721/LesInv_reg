#!/usr/bin/env python
"""Collect scripts/compare_methods.py outputs over subjects: tables, paired tests, cohort consistency.

  python scripts/summarize_eval.py --runs "out/cmp/*" --out out/eval_summary --reference s1

Writes per_subject.csv (one row per subject x method), summary.csv / summary.md
(median [IQR] per method, Wilcoxon signed-rank vs the reference method, which side is better).
Also adds ``cohort_ncc``: mean NCC of each subject's warped b0 with every other subject's
(template brain, lesions excluded) - a template-independent consistency measure.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from lireg.evaluation import pairwise_ncc
from lireg.utils import load_nifti

# metric -> how to compare ("max": higher is better, "min": lower is better, "one": closer to 1)
METRICS = {
    "vent_dice": "max", "vent_msd_mm": "min", "vent_hd95_mm": "min",
    "brain_dice": "max", "brain_hd95_mm": "min", "cohort_ncc": "max",
    "lesion_vol_ratio": "one", "lesion_index": "min", "lesion_abslogj": "min", "ring_abslogj": "min",
    "fold_pct": "min", "logj_std": "min", "jac_p1": "one", "jac_p99": "one", "time_s": "min",
}


def score(x, how):
    return -np.abs(np.log(np.clip(x, 1e-6, None))) if how == "one" else (x if how == "max" else -x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="compare_methods.py output dirs (globs ok)")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", default=None, help="method the others are tested against (default: first model)")
    p.add_argument("--no-cohort", action="store_true", help="skip pairwise NCC (needs all warped b0 in memory)")
    args = p.parse_args()
    from scipy.stats import wilcoxon

    dirs = sorted({d for pat in args.runs for d in glob.glob(pat) if os.path.isfile(os.path.join(d, "metrics.json"))})
    if not dirs:
        sys.exit("no metrics.json found")
    runs = [(d, json.load(open(os.path.join(d, "metrics.json")))) for d in dirs]
    methods = list(dict.fromkeys(m for _, r in runs for m in r["methods"]))
    ref = args.reference or next((m for m in methods if m not in ("affine", "syn", "syn_lesionmask")), methods[0])
    rows = {(r["subject"], m): dict(r["methods"][m]) for _, r in runs for m in r["methods"]}

    if not args.no_cohort and len(runs) > 1:
        tmask = load_nifti(os.path.join(dirs[0], "masks", "template_brain.nii.gz"))[0] > 0
        for m in methods:
            imgs, masks, subs = [], [], []
            for d, r in runs:
                f = os.path.join(d, m, "b0_mni.nii.gz")
                if not os.path.isfile(f):
                    continue
                imgs.append(load_nifti(f)[0][tmask])
                masks.append(~(load_nifti(os.path.join(d, m, "lesion_mni.nii.gz"))[0][tmask] > 0))
                subs.append(r["subject"])
            for s, v in zip(subs, pairwise_ncc(imgs, masks)):
                rows[(s, m)]["cohort_ncc"] = float(v)

    os.makedirs(args.out, exist_ok=True)
    keys = [k for k in METRICS if any(k in v for v in rows.values())]
    keys += sorted({k for v in rows.values() for k in v} - set(keys))
    with open(os.path.join(args.out, "per_subject.csv"), "w") as f:
        f.write("subject,method," + ",".join(keys) + "\n")
        for (s, m), v in sorted(rows.items()):
            f.write(f"{s},{m}," + ",".join("" if not np.isfinite(v.get(k, np.nan)) else f"{v[k]:.6g}" for k in keys) + "\n")

    subjects = sorted({s for s, _ in rows})
    lines = [f"# Registration comparison (n = {len(subjects)} subjects, reference: {ref})", "",
             "median [IQR]; p = Wilcoxon signed-rank vs reference (paired; with n = 5 the smallest possible p is 0.0625); "
             "wins = subjects where the method beats the reference; better = side with the better paired median difference", ""]
    csv = ["metric,method,n,median,q1,q3,p_vs_ref,wins,better"]
    for k in keys:
        how = METRICS.get(k)
        lines += [f"## {k}" + (f" ({ {'max': 'higher', 'min': 'lower', 'one': 'closer to 1'}[how]} is better)" if how else ""),
                  "", "| method | n | median [IQR] | p vs ref | wins | better |", "|---|---|---|---|---|---|"]
        for m in methods:
            x = np.array([rows.get((s, m), {}).get(k, np.nan) for s in subjects], float)
            ok = np.isfinite(x)
            if not ok.any():
                continue
            q1, med, q3 = np.percentile(x[ok], [25, 50, 75])
            pv, wins, better = "", "", ""
            if m != ref and how:
                y = np.array([rows.get((s, ref), {}).get(k, np.nan) for s in subjects], float)
                both = ok & np.isfinite(y)
                if both.any():
                    dxy = score(x[both], how) - score(y[both], how)
                    wins = f"{int((dxy > 0).sum())}/{int(both.sum())}"
                    better = m if np.median(dxy) > 0 else (ref if np.median(dxy) < 0 else "tie")
                    if both.sum() >= 5 and np.any(dxy != 0):
                        pv = f"{wilcoxon(dxy).pvalue:.3g}"
            lines.append(f"| {m} | {ok.sum()} | {med:.4g} [{q1:.4g}, {q3:.4g}] | {pv} | {wins} | {better} |")
            csv.append(f"{k},{m},{ok.sum()},{med:.6g},{q1:.6g},{q3:.6g},{pv},{wins},{better}")
        lines.append("")
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.out, "summary.csv"), "w") as f:
        f.write("\n".join(csv) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
