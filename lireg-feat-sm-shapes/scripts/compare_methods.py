#!/usr/bin/env python
"""Compare lireg model(s) with ANTs SyN on one subject, without ground truth.

All methods start from the same preprocessing and the same ANTs affine (lireg's), so only the
nonlinear part differs:

  affine          : no nonlinear warp (lower bound)
  <model name>    : lireg network(s), e.g. --model s1=runs/s1/stage1_last.pt --model s2=runs/s2/stage2_last.pt
  syn             : ANTs SyN (b0 -> template, MI), brain masks
  syn_lesionmask  : ANTs SyN with the lesion excluded from the cost (cost-function masking)

Writes <out>/metrics.json, <out>/qc.png, <out>/masks/*.nii.gz and <out>/<method>/{b0_mni,lesion_mni,jacobian}.nii.gz.
Collect many subjects with scripts/summarize_eval.py.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from scipy import ndimage

from lireg import evaluation as ev
from lireg import load_model
from lireg.infer import register
from lireg.networks import checkpoint_norm_mode
from lireg.preprocess import prepare_subject, template_brain_mask
from lireg.utils import save_nifti


def run_syn(template, moving, fixed_mask, moving_mask, zooms, iters, metric):
    os.environ.setdefault("ANTS_RANDOM_SEED", "1")   # reproducible metric sampling
    import ants
    kw = dict(origin=(0.0, 0.0, 0.0), spacing=tuple(float(z) for z in zooms), direction=np.eye(3))
    img = lambda a: ants.from_numpy(np.ascontiguousarray(a, dtype=np.float32), **kw)  # noqa: E731
    reg = ants.registration(img(template), img(moving), type_of_transform="SyNOnly", syn_metric=metric,
                            reg_iterations=tuple(iters), mask=img(fixed_mask), moving_mask=img(moving_mask),
                            mask_all_stages=True)
    field = [t for t in reg["fwdtransforms"] if t.endswith((".nii", ".nii.gz"))][0]
    return ev.ants_warp_to_disp(ants.image_read(field).numpy(), zooms)


def qc_png(path, panels, tmask, roi, zooms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = [int(x) for x in np.round(ndimage.center_of_mass(roi if roi.any() else tmask))]
    views = [("axial", lambda a: a[:, :, c[2]].T), ("coronal", lambda a: a[:, c[1], :].T),
             ("sagittal", lambda a: a[c[0], :, :].T)]
    fig, axes = plt.subplots(len(panels), 3, figsize=(9, 3 * len(panels)), squeeze=False)
    for r, (name, b0, les, scsf, tcsf) in enumerate(panels):
        hi = np.percentile(b0[tmask], 99) if tmask.any() else b0.max()
        for k, (vname, cut) in enumerate(views):
            ax = axes[r, k]
            ax.imshow(cut(b0), cmap="gray", origin="lower", vmin=0, vmax=hi)
            for m, col in ((tmask, "r"), (tcsf, "y"), (scsf, "m"), (les, "c")):
                if cut(m).any():
                    ax.contour(cut(m).astype(float), levels=[0.5], colors=col, linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            if k == 0:
                ax.set_ylabel(name)
            if r == 0:
                ax.set_title(vname)
    fig.suptitle("b0 in template space | red: template brain, yellow: template ventricles, "
                 "magenta: subject ventricles (ADC), cyan: lesion", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dwi", required=True)
    p.add_argument("--adc", required=True)
    p.add_argument("--template", required=True)
    p.add_argument("--template-mask", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--subject", default=None, help="name in the summary (default: basename of --out)")
    p.add_argument("--model", action="append", default=[],
                   help="lireg checkpoint, 'name=path' or 'path' (name 'lireg'); repeat for several")
    p.add_argument("--methods", default="affine,models,syn,syn_lesionmask",
                   help="comma list from: affine, models (all --model), syn, syn_lesionmask")
    p.add_argument("--lesion", default=None, help="manual lesion mask (native); default: automatic from DWI/ADC")
    p.add_argument("--syn-iters", default="70,50,20")
    p.add_argument("--syn-metric", default="mattes", choices=["mattes", "CC"])
    p.add_argument("--mask-mode", default="fill", choices=["native", "fill"])
    p.add_argument("--adc-scale", default="auto")
    p.add_argument("--brain-mask", default=None)
    p.add_argument("--strip", default="auto", choices=["auto", "synthstrip", "threshold", "none"])
    p.add_argument("--b-value", type=float, default=1000.0)
    p.add_argument("--no-affine", action="store_true", help="inputs already on the template grid")
    p.add_argument("--save-disp", action="store_true",
                   help="also save each method's displacement (<method>/disp.nii.gz, X x Y x Z x 3, voxels, pull-back)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    subject = args.subject or os.path.basename(os.path.normpath(args.out))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    models = []
    for spec in args.model:
        name, path = spec.split("=", 1) if "=" in spec else ("lireg", spec)
        models.append((name, path))
    if "models" in methods and not models:
        methods.remove("models")

    prep = prepare_subject(args.dwi, args.adc, args.template, args.lesion, args.brain_mask, args.strip, args.adc_scale,
                           not args.no_affine, args.b_value, keep_transform_dir=args.out,
                           mask_mode=args.mask_mode, template_mask_path=args.template_mask)
    vols, tmpl, ref = prep["volumes"], prep["template"], prep["template_img"]
    zooms = tuple(float(z) for z in ref.header.get_zooms()[:3])

    # masks on the template grid (subject: affine-aligned)
    tmask = template_brain_mask(tmpl, args.template_mask)
    roi = ev.csf_roi(tmask, zooms)
    brain = vols.get("brainmask_native", vols["brainmask"]) > 0.5
    adc = vols["adc"]
    csf = ev.subject_csf(adc, brain)
    if args.lesion:
        les = vols["lesion"] > 0.5          # carried through the same affine by prepare_subject
    else:
        les = ev.auto_lesion_mask(vols["dwi"], adc, brain, zooms)
    subj = {"brain": brain, "csf": csf, "lesion": les}
    tm = {"brain": tmask, "t1": tmpl, "roi": roi, "affine": ref.affine, "zooms": zooms}
    for k, v in (("brain_affine", brain), ("csf_affine", csf), ("lesion_affine", les),
                 ("template_brain", tmask), ("ventricle_roi", roi)):
        save_nifti(v, ref, os.path.join(args.out, "masks", f"{k}.nii.gz"), dtype=np.uint8)

    shape = tmpl.shape
    disps = {}
    times = {}
    for m in methods:
        if m == "affine":
            disps["affine"], times["affine"] = np.zeros((3, *shape), np.float32), 0.0
        elif m == "models":
            for name, path in models:
                model, ckpt = load_model(path, args.device)
                t0 = time.time()
                res = register(model, vols, tmpl, args.device, checkpoint_norm_mode(ckpt))
                times[name] = time.time() - t0
                disps[name] = np.moveaxis(res["disp"], -1, 0)
                del model
        elif m in ("syn", "syn_lesionmask"):
            seen = vols["brainmask"] > 0.5                        # the mask lireg's input is cut with
            mmask = seen & ~ndimage.binary_dilation(les, iterations=2) if m == "syn_lesionmask" else seen
            t0 = time.time()
            disps[m] = run_syn(tmpl, vols["b0"], tmask, mmask, zooms,
                               [int(x) for x in args.syn_iters.split(",")], args.syn_metric)
            times[m] = time.time() - t0
        else:
            raise ValueError(f"unknown method {m}")

    results, panels = {}, []
    for name, d in disps.items():
        met, warped = ev.evaluate_displacement(d, subj, tm)
        met["time_s"] = round(times[name], 2)
        results[name] = met
        b0w = ev.warp_np(vols["b0"], d)
        od = os.path.join(args.out, name)
        os.makedirs(od, exist_ok=True)
        save_nifti(b0w, ref, os.path.join(od, "b0_mni.nii.gz"))
        save_nifti(warped["lesion"], ref, os.path.join(od, "lesion_mni.nii.gz"), dtype=np.uint8)
        save_nifti(ev.jacobian_np(d), ref, os.path.join(od, "jacobian.nii.gz"))
        if args.save_disp:
            save_nifti(np.moveaxis(d, 0, -1), ref, os.path.join(od, "disp.nii.gz"))
        panels.append((name, b0w, warped["lesion"], warped["csf"], warped["template_csf"]))
        print(f"{subject} {name:16s} " + "  ".join(f"{k} {v:.3g}" for k, v in met.items()), flush=True)

    out = {"subject": subject, "dwi": args.dwi, "adc": args.adc, "lesion_source": "manual" if args.lesion else "auto",
           "template": args.template, "methods": results,
           "adc_info": {k: v for k, v in prep["adc_info"].items() if not isinstance(v, (list, dict))}}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    qc_png(os.path.join(args.out, "qc.png"), panels, tmask, roi, zooms)


if __name__ == "__main__":
    main()
