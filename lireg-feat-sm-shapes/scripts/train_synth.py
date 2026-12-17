#!/usr/bin/env python
"""Stage 1: pre-train on synthetic data only (label Dice w/o lesion + smoothness).

--preset sm-shapes follows SynthMorph's shape model as in the authors' demo (ported in
matt-kh/synthmorph-torch): 40 label maps of 16 shapes filling the whole volume (16 Perlin noise images,
each warped by its own displacement field, argmax), the same map for both images flipped along random
axes, labels_to_image warps (half-resolution SVF, scales 8/16/32, std 3) and labels_to_image intensities
for the fixed image. The moving image keeps LIReg's DWI/ADC physics and lesions.
--preset sm-brains follows SynthMorph's training script for brain label maps (voxelmorph v0.2
train_synthmorph.py defaults): each pair from two different segmentations (--label-maps required), both
flipped identically along random axes, labels_to_image warps (SVF scale 16, std 0.5) and intensities.
Partial coverage (--crop-prob) is separate and off unless given. Explicit options override the preset.
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from lireg import RegNet, SynthConfig, SynthEngine, grad_loss, lesion_excluded_dice_loss, save_checkpoint
from lireg.networks import load_model
from lireg.synth import LESION_MIXES


PRESETS = {
    "none": {},
    "sm-shapes": dict(shape_model="synthmorph", pair_warp="synthmorph", fixed_model="synthmorph",
                      sm_warp_std=3.0, sm_warp_res=[8.0, 16.0, 32.0]),
    "sm-brains": dict(pair_subjects="different", label_flip="axes", pair_warp="synthmorph",
                      fixed_model="synthmorph", sm_warp_std=0.5, sm_warp_res=[16.0]),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="none", choices=list(PRESETS),
                   help="sm-shapes / sm-brains: SynthMorph training (see top of file); explicit options override")
    p.add_argument("--out", required=True, help="output directory for checkpoints")
    p.add_argument("--label-maps", default=None,
                   help="glob of segmentation label maps (NIfTI); default: random-shape label maps")
    p.add_argument("--shape", type=int, nargs=3, default=[160, 192, 160])
    p.add_argument("--n-labels", type=int, default=16, help="random-shape mode only")
    p.add_argument("--shape-model", default="lireg", choices=["lireg", "synthmorph"],
                   help="random label maps: lireg (shapes in an ellipsoidal outline) or synthmorph (sm-shapes)")
    p.add_argument("--pair-warp", default="lireg", choices=["lireg", "synthmorph"],
                   help="deformation of each image of the pair: lireg or SynthMorph labels_to_image")
    p.add_argument("--fixed-model", default="lireg", choices=["lireg", "synthmorph"],
                   help="fixed-image intensities: lireg or SynthMorph labels_to_image")
    p.add_argument("--pair-subjects", default="same", choices=["same", "different"],
                   help="--label-maps: one map deformed twice, or two different maps per pair (sm-brains)")
    p.add_argument("--label-flip", default="lr", choices=["lr", "axes"],
                   help="--label-maps: L-R flip, or flip along a random subset of axes (same for both maps)")
    p.add_argument("--sm-warp-std", type=float, default=3.0, help="synthmorph pair warp: SVF std (half-res voxels)")
    p.add_argument("--sm-warp-res", type=float, nargs="+", default=[8.0, 16.0, 32.0],
                   help="synthmorph pair warp: SVF scales relative to the image")
    p.add_argument("--sm-num-labels", type=int, default=16, help="synthmorph shapes: labels per map")
    p.add_argument("--sm-num-maps", type=int, default=40, help="synthmorph shapes: label maps generated")
    p.add_argument("--crop-prob", type=float, default=0.0,
                   help="probability of blanking a slab of the moving image (partial coverage)")
    p.add_argument("--crop-max-frac", type=float, default=0.3, help="max fraction of the axis blanked")
    p.add_argument("--crop-axes", type=int, nargs="+", default=[2], help="axes that may be cropped (2 = I-S)")
    p.add_argument("--enc", type=int, nargs="+", default=None, help="U-Net encoder widths (default 16 32 32 32)")
    p.add_argument("--dec", type=int, nargs="+", default=None, help="U-Net decoder widths (same length as --enc)")
    p.add_argument("--iters", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda-smooth", type=float, default=1.0)
    p.add_argument("--int-steps", type=int, default=7)
    p.add_argument("--int-downsize", type=int, default=2)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--resume", default=None)
    p.add_argument("--lesion-mix", default="typed+random", choices=list(LESION_MIXES),
                   help="synthetic lesion types: acute only, or acute/subacute(T2 shine-through)/chronic (+random)")
    p.add_argument("--norm-mode", default="median", choices=["median", "percentile"],
                   help="moving-channel normalisation (median is robust to bright T2-shine-through lesions)")
    p.add_argument("--amp", action="store_true", help="bf16 autocast for the network")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pre, _ = p.parse_known_args()
    p.set_defaults(**PRESETS[pre.preset])
    args = p.parse_args()
    if args.preset == "sm-brains" and not args.label_maps:
        p.error("--preset sm-brains needs --label-maps (segmentations, e.g. neurite-oasis aligned_seg35)")

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)
    maps = None
    if args.label_maps:
        import nibabel as nib
        files = sorted(glob.glob(args.label_maps))
        assert files, f"no files match {args.label_maps}"
        maps = []
        for k, f in enumerate(files):   # compact integers: hundreds of 1 mm maps fit in a few GB
            m = np.asarray(nib.load(f).dataobj)
            m = np.rint(m).astype(np.int64) if np.issubdtype(m.dtype, np.floating) else m
            maps.append(m.astype(np.uint8 if m.max() < 256 else np.int16 if m.max() < 32768 else np.int32))
            if (k + 1) % 50 == 0:
                print(f"  read {k + 1}/{len(files)} label maps", flush=True)
        print(f"loaded {len(maps)} label maps")
    cfg = SynthConfig(shape=tuple(args.shape), n_labels=args.n_labels, lesion_mix=LESION_MIXES[args.lesion_mix],
                      norm_mode=args.norm_mode, shape_model=args.shape_model, pair_warp=args.pair_warp,
                      fixed_model=args.fixed_model, sm_num_labels=args.sm_num_labels,
                      pair_subjects=args.pair_subjects, label_flip=args.label_flip,
                      sm_pair_warp_std=args.sm_warp_std, sm_pair_warp_res=tuple(args.sm_warp_res),
                      sm_num_maps=args.sm_num_maps, crop_prob=args.crop_prob,
                      crop_max_frac=args.crop_max_frac, crop_axes=tuple(args.crop_axes))
    engine = SynthEngine(cfg, maps, dev)
    print(f"labels (incl. background): {engine.n_labels}")

    step = 0
    if args.resume:
        model, ckpt = load_model(args.resume, dev)
        step = ckpt["step"]
    else:
        width = {k: v for k, v in (("enc", args.enc), ("dec", args.dec)) if v}
        model = RegNet(int_steps=args.int_steps, int_downsize=args.int_downsize, **width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.resume and ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])

    model.train()
    t0 = time.time()
    while step < args.iters:
        batch = engine.sample(args.batch)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp):
            disp, _ = model(batch["moving"], batch["fixed"])
        disp = disp.float()
        l_dice = lesion_excluded_dice_loss(disp, batch["moving_labels"], batch["fixed_labels"],
                                           batch["lesion"], engine.n_labels, fov=batch.get("fov"))
        l_smooth = grad_loss(disp)
        loss = l_dice + args.lambda_smooth * l_smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % args.log_every == 0:
            print(f"[{step:7d}] loss {loss.item():.4f}  dice {l_dice.item():.4f}  "
                  f"smooth {l_smooth.item():.4f}  ({(time.time() - t0) / args.log_every:.2f}s/it)",
                  flush=True)
            t0 = time.time()
        if step % args.save_every == 0 or step == args.iters:
            save_checkpoint(os.path.join(args.out, f"stage1_{step:07d}.pt"), model, opt, step,
                            {"n_labels": engine.n_labels, "args": vars(args)})
            save_checkpoint(os.path.join(args.out, "stage1_last.pt"), model, opt, step,
                            {"n_labels": engine.n_labels, "args": vars(args)})


if __name__ == "__main__":
    main()
