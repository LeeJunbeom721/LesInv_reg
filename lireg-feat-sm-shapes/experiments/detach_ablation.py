#!/usr/bin/env python
"""Ablation on dummy data: does warping w(x) with a detached field matter in stage 2?

Setup (ground truth known):
  template F            : smooth multi-label "anatomy" with random intensities
  moving   M            : F deformed by a known diffeomorphism, plus a bright lesion that has no
                          counterpart in F (template-absent signal), plus Rician-like noise
  w(x)                  : 1 - lesion (soft), on the moving grid
  u_gt                  : the true displacement, warp(M, u_gt) ~ F

For each seed, the same SVF is optimised from zero (instance optimisation, no network, so only the
loss differs) with the stage-2 loss  weighted MIND/LNCC + lambda * smoothness, once with
warp(w, disp.detach()) and once with warp(w, disp).

Reported:
  loss          final loss value (lower is NOT better here if obtained via the shortcut)
  EPE_brain     mean |u - u_gt| (voxels) over the template foreground, lesion excluded
  EPE_peri      mean |u - u_gt| in a 4-voxel ring around the lesion (where the shortcut acts)
  lesion_vol    warped-lesion volume / true warped-lesion volume (1 = preserved)
  logJ_lesion   mean log det(Jacobian) inside the true lesion (0 = no artificial expansion)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from lireg.losses import grad_loss, weighted_similarity_loss
from lireg.transforms import (gaussian_blur, identity_grid, integrate_svf, jacobian_determinant,
                              resize_disp, smooth_noise, warp)


def make_case(shape, seed, lesion_radius, lesion_contrast, def_std, w_mode="soft"):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    D, H, W = shape
    grid = identity_grid(shape)
    c = torch.tensor([(s - 1) / 2 for s in shape]).view(3, 1, 1, 1)
    half = torch.tensor([s / 2 for s in shape]).view(3, 1, 1, 1)
    fg = ((((grid - c) / (0.8 * half)) ** 2).sum(0, keepdim=True) < 1).float()[None]
    labels = smooth_noise(1, 6, shape, 8).argmax(1, keepdim=True)
    means = torch.rand(6, generator=g) * 0.8 + 0.2
    F_img = gaussian_blur(means[labels] * fg, 0.7)

    svf = smooth_noise(1, 3, shape, 10, std=def_std)
    u_gt = integrate_svf(svf)                     # template -> moving lookup
    M = warp(F_img, integrate_svf(-svf))          # so that warp(M, u_gt) ~ F

    # lesion on the moving grid, inside the brain, away from the border
    fg_m = warp(fg, integrate_svf(-svf))
    ctr = torch.tensor([D * 0.55, H * 0.45, W * 0.5]).view(3, 1, 1, 1)
    les = ((((grid - ctr) / lesion_radius) ** 2).sum(0, keepdim=True) < 1).float()[None] * (fg_m > 0.5)
    les_soft = gaussian_blur(les, 1.0)
    M = M * (1 - les_soft) + les_soft * lesion_contrast
    sigma = 0.02
    M = torch.sqrt((M + sigma * torch.randn_like(M)) ** 2 + (sigma * torch.randn_like(M)) ** 2) * (fg_m > 0.5)
    if w_mode == "soft":        # soft edge, like a sigmoid-based w(x)
        w = 1.0 - les_soft
    elif w_mode == "dilated":   # hard zero over the lesion plus a margin
        w = 1.0 - (F.max_pool3d(les, 7, 1, 3) > 0).float()
    else:                       # "none": no weighting at all
        w = torch.ones_like(les)
    return F_img, M, w, u_gt, les, fg


def optimise(F_img, M, w, sim, detach, iters, lam, lr, down=2):
    low = [s // down for s in F_img.shape[2:]]
    svf = torch.zeros(1, 3, *low, requires_grad=True)
    opt = torch.optim.Adam([svf], lr=lr)
    for _ in range(iters):
        disp = resize_disp(integrate_svf(svf), F_img.shape[2:])
        loss = weighted_similarity_loss(M, F_img, w, disp, sim, detach_weight=detach) + lam * grad_loss(disp)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        disp = resize_disp(integrate_svf(svf), F_img.shape[2:])
        final = weighted_similarity_loss(M, F_img, w, disp, sim, detach_weight=True) + lam * grad_loss(disp)
    return disp.detach(), final.item()


def metrics(disp, u_gt, les, fg):
    les_true = warp(les, u_gt) > 0.5                  # lesion in template space under the truth
    les_est = warp(les, disp) > 0.5
    ring = (F.max_pool3d(les_true.float(), 9, 1, 4) > 0) & ~les_true
    brain = (fg > 0) & ~les_true
    epe = (disp - u_gt).norm(dim=1, keepdim=True)
    logj = torch.log(jacobian_determinant(disp).clamp_min(1e-6))
    return {"EPE_brain": epe[brain].mean().item(), "EPE_peri": epe[ring].mean().item(),
            "lesion_vol": les_est.sum().item() / max(les_true.sum().item(), 1),
            "logJ_lesion": logj[les_true].mean().item()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", type=int, nargs=3, default=[48, 48, 48])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--sim", default="mind", choices=["mind", "lncc"])
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--lesion-radius", type=float, default=7.0)
    p.add_argument("--lesion-contrast", type=float, default=1.5)
    p.add_argument("--def-std", type=float, default=2.0)
    p.add_argument("--w-mode", default="soft", choices=["soft", "dilated", "none"],
                   help="shape of w(x): soft edge, hard + 3-voxel margin, or no weighting")
    args = p.parse_args()

    keys = ["loss", "EPE_brain", "EPE_peri", "lesion_vol", "logJ_lesion"]
    res = {True: [], False: []}
    for seed in range(args.seeds):
        F_img, M, w, u_gt, les, fg = make_case(tuple(args.shape), seed, args.lesion_radius,
                                               args.lesion_contrast, args.def_std, args.w_mode)
        base = metrics(torch.zeros_like(u_gt), u_gt, les, fg)
        for detach in (True, False):
            disp, loss = optimise(F_img, M, w, args.sim, detach, args.iters, args.lam, args.lr)
            m = {"loss": loss, **metrics(disp, u_gt, les, fg)}
            res[detach].append(m)
            print(f"seed {seed} detach={detach!s:5}  " + "  ".join(f"{k} {m[k]:.4f}" for k in keys)
                  + f"   (identity EPE_brain {base['EPE_brain']:.3f})", flush=True)

    print(f"\nmean +- sd over {args.seeds} seeds (sim={args.sim}, w={args.w_mode})")
    print(f"{'':14}" + "".join(f"{k:>20}" for k in keys))
    for detach in (True, False):
        row = []
        for k in keys:
            v = torch.tensor([r[k] for r in res[detach]])
            row.append(f"{v.mean():9.4f} +- {v.std():6.4f}")
        print(f"{'detach' if detach else 'no detach':14}" + "".join(f"{x:>20}" for x in row))
    wins = sum(a["EPE_peri"] < b["EPE_peri"] for a, b in zip(res[True], res[False]))
    print(f"\nEPE_peri lower with detach in {wins}/{args.seeds} seeds")


if __name__ == "__main__":
    main()
