#!/usr/bin/env python
"""Preprocess subjects for stage-2 fine-tuning (or inspection):
physics (b0_syn, w) -> skull strip -> affine to template. Writes <out>/<id>/{dwi,adc,b0,w,brainmask}.nii.gz

CSV columns: id,dwi,adc[,lesion][,brainmask]
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lireg.preprocess import prepare_subject
from lireg.utils import save_nifti


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--template", required=True, help="skull-stripped template (e.g. MNI152 brain)")
    p.add_argument("--out", required=True)
    p.add_argument("--strip", default="auto", choices=["auto", "synthstrip", "threshold", "none"])
    p.add_argument("--adc-scale", default="auto", help="factor to mm^2/s, e.g. 1e-6; 'auto' guesses")
    p.add_argument("--no-affine", action="store_true")
    p.add_argument("--b-value", type=float, default=1000.0)
    p.add_argument("--mask-mode", default="native", choices=["native", "fill"],
                   help="fill: keep the subject brain-mask boundary but fill its holes (gaps from thresholding) "
                        "with the template brain mask eroded by --core-erode-mm")
    p.add_argument("--template-mask", default=None,
                   help="template brain mask, e.g. MNI152_T1_1mm_brain_mask.nii.gz (default: template > 0)")
    p.add_argument("--core-erode-mm", type=float, default=5.0,
                   help="fill mode: erosion of the template mask that defines 'certainly brain' (mm)")
    p.add_argument("--band-mm", type=float, default=6.0,
                   help="fill mode: remove mask voxels farther than this outside the template brain (orbits, "
                        "sinuses, skull-base EPI pile-up); 0 = off")
    p.add_argument("--skip-missing", action="store_true",
                   help="skip subjects whose files are missing instead of stopping")
    p.add_argument("--continue-on-error", action="store_true",
                   help="log a failing subject and go on with the next one")
    args = p.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not os.path.isfile(args.template):
        sys.exit(f"error: template not found: {args.template}")

    # relative paths in the CSV are relative to the CSV's own folder
    base = os.path.dirname(os.path.abspath(args.csv))
    missing, ok_rows = [], []
    for r in rows:
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
        lost = []
        for k in ("dwi", "adc", "lesion", "brainmask"):
            if r.get(k):
                r[k] = os.path.normpath(os.path.join(base, os.path.expanduser(r[k])))
                if not os.path.isfile(r[k]):
                    lost.append(f"{k}: {r[k]}")
        if not r.get("dwi") or not r.get("adc"):
            lost.append("dwi/adc column empty")
        (missing.append((r.get("id", "?"), lost)) if lost else ok_rows.append(r))
    if missing:
        print(f"{len(missing)}/{len(rows)} subject(s) have missing files:")
        for sid, lost in missing[:30]:
            print(f"  {sid}: " + "; ".join(lost))
        if not args.skip_missing:
            sys.exit("error: fix the paths in the CSV (or regenerate it with make_subjects_csv.py "
                     "in the current location), or pass --skip-missing")
    failed = []
    for r in ok_rows:
        sid = r["id"]
        d = os.path.join(args.out, sid)
        os.makedirs(d, exist_ok=True)
        try:
            prep = prepare_subject(r["dwi"], r["adc"], args.template, r.get("lesion") or None,
                                   r.get("brainmask") or None, args.strip, args.adc_scale,
                                   not args.no_affine, args.b_value, keep_transform_dir=d,
                                   mask_mode=args.mask_mode, template_mask_path=args.template_mask,
                                   core_erode_mm=args.core_erode_mm, band_mm=args.band_mm)
        except Exception as e:
            if not args.continue_on_error:
                raise
            print(f"{sid}: FAILED ({type(e).__name__}: {e})", flush=True)
            failed.append(sid)
            continue
        for k, v in prep["volumes"].items():
            save_nifti(v, prep["template_img"], os.path.join(d, f"{k}.nii.gz"))
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({**prep["adc_info"], "transforms": prep["transforms"], **r}, f, indent=1)
        ai = prep["adc_info"]
        flag = "" if ai["adc_scale_ok"] else "  [WARN: ambiguous ADC scale, set --adc-scale]"
        print(f"{sid}: done (adc_scale={ai['adc_scale']:g}, brain median ADC="
              f"{ai['adc_median_mm2s']:.3g} mm^2/s){flag}", flush=True)
    print(f"finished: {len(ok_rows) - len(failed)} ok, {len(failed)} failed, {len(missing)} skipped (missing files)")


if __name__ == "__main__":
    main()
