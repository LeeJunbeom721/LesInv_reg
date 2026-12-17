#!/usr/bin/env python
"""Inference: DWI/ADC -> b0_syn + w -> skull strip + affine (MNI) -> 1 forward pass ->
warp DWI, ADC (and lesion mask, if given) to template space."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from lireg import load_model
from lireg.networks import checkpoint_norm_mode
from lireg.infer import register
from lireg.preprocess import prepare_subject
from lireg.utils import save_nifti


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--dwi", required=True, help="b1000 (trace) DWI")
    p.add_argument("--adc", required=True)
    p.add_argument("--template", required=True, help="skull-stripped template (e.g. MNI152 brain)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--lesion", default=None, help="optional lesion mask to carry to template space")
    p.add_argument("--brain-mask", default=None)
    p.add_argument("--strip", default="auto", choices=["auto", "synthstrip", "threshold", "none"])
    p.add_argument("--adc-scale", default="auto")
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
    p.add_argument("--save-intermediate", action="store_true", help="also save affine-only volumes")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    prep = prepare_subject(args.dwi, args.adc, args.template, args.lesion, args.brain_mask, args.strip,
                           args.adc_scale, not args.no_affine, args.b_value, keep_transform_dir=args.out,
                           mask_mode=args.mask_mode, template_mask_path=args.template_mask,
                           core_erode_mm=args.core_erode_mm, band_mm=args.band_mm)
    ref = prep["template_img"]
    if args.save_intermediate:
        for k, v in prep["volumes"].items():
            save_nifti(v, ref, os.path.join(args.out, f"{k}_affine.nii.gz"))

    model, ckpt = load_model(args.model, args.device)
    norm_mode = checkpoint_norm_mode(ckpt)
    res = register(model, prep["volumes"], prep["template"], args.device, norm_mode)
    for k in ("dwi", "adc", "b0", "w", "lesion", "brainmask", "jacobian", "disp"):
        if k in res:
            save_nifti(res[k], ref, os.path.join(args.out, f"{k}_mni.nii.gz" if k not in ("jacobian", "disp")
                                                 else f"{k}.nii.gz"))
    stats = {**res["stats"], "norm_mode": norm_mode, **prep["adc_info"], "affine_transforms": prep["transforms"]}
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
