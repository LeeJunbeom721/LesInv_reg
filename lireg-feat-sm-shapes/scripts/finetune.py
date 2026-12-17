#!/usr/bin/env python
"""Stage 2 (optional): unsupervised fine-tuning on real DWI/ADC with w(x)-weighted MIND/LNCC.

By default every step also takes one synthetic batch with the stage-1 loss (lesion-excluded Dice +
smoothness), weighted by --lam-synth-dice. In the dummy-data ablation
(experiments/stage2_combos.py) plain stage 2 lowered both alignment and lesion-position Dice,
while adding this term kept stage-1 performance; set --lam-synth-dice 0 for plain stage 2.

Input: directories written by scripts/preprocess.py (already on the template grid).
The similarity weight in template space is warp(w, phi) * template_mask, so voxels with the
restricted-diffusion signature do not drive the alignment.
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

import glob as _glob

import numpy as np

from lireg import SynthConfig, SynthEngine, grad_loss, load_model, save_checkpoint
from lireg.losses import lesion_excluded_dice_loss, lesion_volume_loss, weighted_similarity_loss
from lireg.infer import network_inputs
from lireg.networks import checkpoint_norm_mode
from lireg.synth import LESION_MIXES
from lireg.utils import load_nifti, to_tensor


class SubjectSet(torch.utils.data.Dataset):
    def __init__(self, root, template, norm_mode="median"):
        self.norm_mode = norm_mode
        self.dirs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isfile(os.path.join(d, "w.nii.gz")))
        assert self.dirs, f"no preprocessed subjects in {root}"
        self.template = template

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        vols = {k: load_nifti(os.path.join(self.dirs[i], f"{k}.nii.gz"))[0]
                for k in ("dwi", "adc", "b0", "w", "brainmask")}
        moving, fixed = network_inputs(vols, self.template, norm_mode=self.norm_mode)
        return moving[0], fixed[0], to_tensor(vols["w"])[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", required=True, help="stage-1 checkpoint")
    p.add_argument("--data", required=True, help="output dir of scripts/preprocess.py")
    p.add_argument("--template", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sim", default="mind", choices=["mind", "lncc"])
    p.add_argument("--sim-channel", type=int, default=0, help="moving channel compared to template (0=b0_syn)")
    p.add_argument("--lambda-smooth", type=float, default=1.0)
    p.add_argument("--lam-synth-dice", type=float, default=0.1,
                   help="weight of the synthetic stage-1 loss mixed into each step (0 = off)")
    p.add_argument("--synth-shape", type=int, nargs=3, default=None,
                   help="synthetic sample shape (default: the stage-1 training shape stored in --init)")
    p.add_argument("--synth-label-maps", default=None,
                   help="glob of label maps for synthesis (default: as in stage 1)")
    p.add_argument("--lam-vol", type=float, default=0.0,
                   help="lesion volume-preservation prior (default off: no benefit in the ablation)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)
    template, _ = load_nifti(args.template)
    model, ckpt = load_model(args.init, dev)
    s1 = ckpt.get("extra", {}).get("args", {})
    args.norm_mode = checkpoint_norm_mode(ckpt)        # must match stage 1; saved again in the stage-2 ckpt
    loader = torch.utils.data.DataLoader(SubjectSet(args.data, template, args.norm_mode), batch_size=1,
                                         shuffle=True, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    engine = None
    if args.lam_synth_dice > 0:
        shape = tuple(args.synth_shape or s1.get("shape") or template.shape)
        pattern = args.synth_label_maps or s1.get("label_maps")
        maps = None
        if pattern:
            import nibabel as nib
            maps = [np.asarray(nib.load(f).dataobj).astype(np.int64) for f in sorted(_glob.glob(pattern))]
        engine = SynthEngine(SynthConfig(shape=shape, n_labels=s1.get("n_labels", 16), norm_mode=args.norm_mode,
                                         lesion_mix=LESION_MIXES[s1.get("lesion_mix", "acute")]), maps or None, dev)
        print(f"mixing synthetic stage-1 loss (lambda={args.lam_synth_dice}, shape={shape}, "
              f"labels={engine.n_labels})", flush=True)

    step = 0
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for moving, fixed, w in loader:
            moving, fixed, w = moving.to(dev), fixed.to(dev), w.to(dev)
            disp, _ = model(moving, fixed)
            l_sim = weighted_similarity_loss(moving[:, args.sim_channel:args.sim_channel + 1],
                                             fixed, w, disp, args.sim)
            l_smooth = grad_loss(disp)
            loss = l_sim + args.lambda_smooth * l_smooth
            if args.lam_vol > 0:
                loss = loss + args.lam_vol * lesion_volume_loss(disp, w)
            if engine is not None:
                b = engine.sample(1)
                d2, _ = model(b["moving"], b["fixed"])
                l_syn = lesion_excluded_dice_loss(d2, b["moving_labels"], b["fixed_labels"], b["lesion"],
                                                  engine.n_labels, fov=b.get("fov")) + grad_loss(d2)
                loss = loss + args.lam_synth_dice * l_syn
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            step += 1
        print(f"epoch {ep + 1}: loss {tot / len(loader):.4f} ({time.time() - t0:.0f}s)", flush=True)
        save_checkpoint(os.path.join(args.out, "stage2_last.pt"), model, opt, step, {"args": vars(args)})


if __name__ == "__main__":
    main()
