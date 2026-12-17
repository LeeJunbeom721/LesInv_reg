#!/usr/bin/env python
"""Stage-2 fine-tuning options on dummy data with a known lesion position.

Pipeline (small scale, CPU-friendly):
 1. Stage 1: train a small RegNet on the synthesis engine (lesion-excluded Dice + smoothness).
 2. "Pseudo-real" cohort: synthetic pairs whose lesion is placed in a shared base space, so its
    true position in template space is known. w(x) is computed exactly as at inference
    (physics.lesion_weight on the moving DWI/ADC channels, soft sigmoid edges).
 3. From the same stage-1 checkpoint, fine-tune with each option:
      FT      : w-weighted MIND + smoothness                      (current stage 2)
      +V      : + volume-preservation prior  sum (1-w)(log|J|)^2   (lesion_volume_loss)
      +D      : + synthetic lesion-excluded Dice on fresh engine samples (anti-forgetting)
      +Wd     : w with a hard margin, 1 - maxpool(1 - w)
 4. Evaluate on the fine-tune cohort ("cohort", transductive, the usual use of stage 2) and on
    held-out pairs: label Dice excluding the lesion (alignment), lesion Dice and volume ratio vs
    the true template-space lesion (lesion preservation), folding.
"""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from lireg import RegNet, SynthConfig, SynthEngine
from lireg.losses import (grad_loss, lesion_excluded_dice_loss, lesion_volume_loss,
                          weighted_similarity_loss)
from lireg.physics import lesion_weight
from lireg.transforms import jacobian_determinant, warp


class TruthEngine(SynthEngine):
    """Engine variant that also returns the true lesion mask in fixed (template) space."""

    _preset = None

    def _lesions(self, fg):
        return self._preset if self._preset is not None else super()._lesions(fg)

    @torch.no_grad()
    def sample_with_truth(self, B=1):
        base = self._base_labels(B)
        d_fix, d_mov = self._random_disp(B), self._random_disp(B)
        lab_fix = warp(base, d_fix, mode="nearest")
        lab_mov = warp(base, d_mov, mode="nearest")
        les_base = super()._lesions((base > 0).float())
        self._preset = warp(les_base, d_mov, mode="nearest") * (lab_mov > 0)
        try:
            fixed = self._fixed_image(lab_fix)
            moving, lab_mov, lesion = self._moving_images(lab_mov)
        finally:
            self._preset = None
        les_fix = warp(les_base, d_fix, mode="nearest") * (lab_fix > 0)
        fg = (lab_mov > 0).float()
        w = torch.stack([lesion_weight(moving[b, 1], moving[b, 2], fg[b, 0]) for b in range(B)])[:, None]
        return {"moving": moving, "fixed": fixed, "moving_labels": lab_mov, "fixed_labels": lab_fix,
                "lesion": lesion, "lesion_fixed_true": les_fix, "w": w}


def dice(a, b):
    a, b = a.float(), b.float()
    return (2 * (a * b).sum() / (a.sum() + b.sum()).clamp_min(1)).item()


@torch.no_grad()
def evaluate(model, cases, n_labels):
    model.eval()
    out = {"label_dice": [], "lesion_dice": [], "lesion_vol": [], "fold_pct": []}
    for c in cases:
        disp, _ = model(c["moving"], c["fixed"])
        out["label_dice"].append(1 - lesion_excluded_dice_loss(disp, c["moving_labels"], c["fixed_labels"],
                                                               c["lesion"], n_labels).item())
        est = warp(c["lesion"], disp) > 0.5
        true = c["lesion_fixed_true"] > 0
        out["lesion_dice"].append(dice(est, true))
        out["lesion_vol"].append(est.sum().item() / max(true.sum().item(), 1))
        out["fold_pct"].append(100 * (jacobian_determinant(disp) <= 0).float().mean().item())
    return {k: sum(v) / len(v) for k, v in out.items()}


def train_stage1(engine, iters, lr, log):
    model = RegNet(enc=(16, 32, 32, 32), dec=(32, 32, 32, 32), extra=(16, 16))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for it in range(1, iters + 1):
        b = engine.sample(1)
        disp, _ = model(b["moving"], b["fixed"])
        l = lesion_excluded_dice_loss(disp, b["moving_labels"], b["fixed_labels"], b["lesion"], engine.n_labels)
        loss = l + grad_loss(disp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0:
            log(f"  stage1 {it}/{iters} dice-loss {l.item():.4f}")
    return model


def finetune(model, cohort, engine, iters, lr, lam_smooth, lam_vol, lam_dice, dilate_w, log, name):
    model = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for it in range(1, iters + 1):
        c = cohort[(it - 1) % len(cohort)]
        w = c["w"]
        if dilate_w:
            w = 1 - F.max_pool3d(1 - w, 7, 1, 3)
        disp, _ = model(c["moving"], c["fixed"])
        loss = weighted_similarity_loss(c["moving"][:, :1], c["fixed"], w, disp, "mind") + lam_smooth * grad_loss(disp)
        if lam_vol:
            loss = loss + lam_vol * lesion_volume_loss(disp, w)
        if lam_dice:
            s = engine.sample(1)
            d2, _ = model(s["moving"], s["fixed"])
            loss = loss + lam_dice * (lesion_excluded_dice_loss(d2, s["moving_labels"], s["fixed_labels"],
                                                                s["lesion"], engine.n_labels) + grad_loss(d2))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0:
            log(f"  {name} {it}/{iters} loss {loss.item():.4f}")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", type=int, nargs=3, default=[48, 48, 48])
    p.add_argument("--stage1-iters", type=int, default=1500)
    p.add_argument("--ft-iters", type=int, default=300)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--lam-smooth", type=float, default=1.0, help="stage-2 smoothness weight")
    p.add_argument("--lam-vol", type=float, default=1.0)
    p.add_argument("--lam-dice", type=float, default=0.1)
    p.add_argument("--n-cohort", type=int, default=12)
    p.add_argument("--n-heldout", type=int, default=8)
    p.add_argument("--out", default="experiments/results/stage2_combos")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    torch.manual_seed(args.seed)
    S = tuple(args.shape)
    engine = SynthEngine(SynthConfig(shape=S, n_labels=12), device="cpu")
    ckpt = os.path.join(args.out, "stage1.pt")
    t0 = time.time()
    if os.path.isfile(ckpt):
        model = RegNet(enc=(16, 32, 32, 32), dec=(32, 32, 32, 32), extra=(16, 16))
        model.load_state_dict(torch.load(ckpt))
        log(f"loaded {ckpt}")
    else:
        model = train_stage1(engine, args.stage1_iters, 1e-4, log)
        torch.save(model.state_dict(), ckpt)
        log(f"stage 1 done in {time.time() - t0:.0f}s")

    truth = TruthEngine(SynthConfig(shape=S, n_labels=12, lesion_prob=1.0, max_lesions=2,
                                    lesion_radius=(4.0, 10.0)), device="cpu")
    torch.manual_seed(1000 + args.seed)
    cohort = [truth.sample_with_truth(1) for _ in range(args.n_cohort)]
    heldout = [truth.sample_with_truth(1) for _ in range(args.n_heldout)]

    conds = {
        "stage1 only": None,
        "FT": dict(lam_vol=0, lam_dice=0, dilate_w=False),
        "FT+V": dict(lam_vol=args.lam_vol, lam_dice=0, dilate_w=False),
        "FT+D": dict(lam_vol=0, lam_dice=args.lam_dice, dilate_w=False),
        "FT+V+D": dict(lam_vol=args.lam_vol, lam_dice=args.lam_dice, dilate_w=False),
        "FT+V+Wd": dict(lam_vol=args.lam_vol, lam_dice=0, dilate_w=True),
        "FT+V+D+Wd": dict(lam_vol=args.lam_vol, lam_dice=args.lam_dice, dilate_w=True),
    }
    results = {}
    for name, kw in conds.items():
        t1 = time.time()
        torch.manual_seed(args.seed)
        m = model if kw is None else finetune(model, cohort, engine, args.ft_iters, args.ft_lr, args.lam_smooth,
                                              log=log, name=name, **kw)
        results[name] = {"cohort": evaluate(m, cohort, engine.n_labels),
                         "heldout": evaluate(m, heldout, engine.n_labels)}
        log(f"{name}: {json.dumps(results[name])} ({time.time() - t1:.0f}s)")
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=1)

    keys = ["label_dice", "lesion_dice", "lesion_vol", "fold_pct"]
    for split in ("cohort", "heldout"):
        log(f"\n[{split}]  " + "".join(f"{k:>13}" for k in keys))
        for name, r in results.items():
            log(f"{name:12}" + "".join(f"{r[split][k]:13.4f}" for k in keys))


if __name__ == "__main__":
    main()
