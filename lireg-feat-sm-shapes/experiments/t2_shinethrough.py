#!/usr/bin/env python
"""T2 shine-through / non-restricted lesions: which training scheme keeps registration invariant?

Lesion types rendered by the synthesis engine (lireg/synth.py, SynthConfig.lesion_mix):
  acute    : DWI up, ADC down              (restricted diffusion; what w(x) targets)
  subacute : DWI up via T2, ADC ~ normal   (pseudonormalisation / T2 shine-through)
  chronic  : ADC up, T2 up, DWI ~ iso      (CSF-like encephalomalacia)
  random   : any ADC x S0 combination

Stage-1 variants (same iterations / seed, only the lesion synthesis or input differs):
  none          no lesions in training
  acute         acute only                          (original design)
  typed         acute + subacute + chronic
  random        random contrast only
  typed+random  acute + subacute + chronic + random
  typed+random+wch   as typed+random, plus a 4th input channel w_dwi = 1 - sigmoid(z_DWI)
  *+mednorm     moving channels normalised by the brain median instead of the 0.5/99.5 percentiles
                (a bright lesion can move the upper percentile and rescale the whole channel)

Evaluation: for each lesion type, paired test cases rendered twice from the same random state,
with and without the lesion, so any change of phi is caused by the lesion alone.
  label_dice       label Dice outside the lesion (alignment)
  clean_dice       label Dice on the lesion-free render (cost on healthy anatomy)
  lesion_dice/vol  warped lesion vs its true template-space position / volume (1 = preserved)
  inv_lesion/peri  mean |phi_lesion - phi_clean| (voxels) inside the true lesion / 6-voxel ring
                   -> 0 means the lesion did not move the registration (lesion invariance)

Stage 2 (optional sweep on one stage-1 model): FT+D with w_restricted (current physics w),
w_dwi (any DWI hyperintensity, also shine-through) or their product.

Usage:
  python experiments/t2_shinethrough.py train --variant typed+random --seed 0
  python experiments/t2_shinethrough.py eval
  python experiments/t2_shinethrough.py stage2 --variant typed+random
  python experiments/t2_shinethrough.py report
"""
import argparse
import copy
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from lireg import RegNet, SynthConfig, SynthEngine
from lireg.losses import grad_loss, lesion_excluded_dice_loss, weighted_similarity_loss
from lireg.physics import lesion_weight, zscore
from lireg.transforms import jacobian_determinant, warp
from lireg.utils import normalize

OUT = os.environ.get("LIREG_T2_OUT", os.path.join(os.path.dirname(__file__), "results", "t2_shinethrough"))
SHAPE = (48, 48, 48)
N_LABELS = 12
TYPES = ("acute", "subacute", "chronic")
_ACUTE = (("acute", 1.0),)
_TYPED = (("acute", 1.0), ("subacute", 1.0), ("chronic", 1.0))
_ALL = _TYPED + (("random", 1.0),)
VARIANTS = {  # name -> (SynthConfig kwargs, w-channel input, normalisation mode)
    "none": (dict(lesion_prob=0.0), False, "percentile"),
    "acute": (dict(lesion_mix=_ACUTE), False, "percentile"),
    "typed": (dict(lesion_mix=_TYPED), False, "percentile"),
    "random": (dict(lesion_mix=(("random", 1.0),)), False, "percentile"),
    "typed+random": (dict(lesion_mix=_ALL), False, "percentile"),
    "typed+random+wch": (dict(lesion_mix=_ALL), True, "percentile"),
    "acute+mednorm": (dict(lesion_mix=_ACUTE), False, "median"),
    "typed+random+mednorm": (dict(lesion_mix=_ALL), False, "median"),
    "typed+random+mednorm+wch": (dict(lesion_mix=_ALL), True, "median"),
}
NET = dict(enc=(16, 32, 32, 32), dec=(32, 32, 32, 32), extra=(16, 16))


def w_dwi(moving, fg):
    """Any DWI hyperintensity (acute or shine-through): 1 - sigmoid(z_DWI), 1 outside fg."""
    out = []
    for b in range(moving.shape[0]):
        z = zscore(moving[b, 1], fg[b, 0])
        out.append(torch.where(fg[b, 0] > 0, 1 - torch.sigmoid(z), torch.ones_like(z)))
    return torch.stack(out)[:, None]


def w_restricted(moving, fg):
    return torch.stack([lesion_weight(moving[b, 1], moving[b, 2], fg[b, 0]) for b in range(moving.shape[0])])[:, None]


def net_input(moving, fg, wch):
    return torch.cat([moving, w_dwi(moving, fg)], 1) if wch else moving


def train_cfg(variant):
    kw, _, norm = VARIANTS[variant]
    return SynthConfig(shape=SHAPE, n_labels=N_LABELS, lesion_radius=(2.0, 12.0), norm_mode=norm, **kw)


def norm_of(variant):
    return VARIANTS[variant][2]


# --------------------------------------------------------------------------- train
def cmd_train(args):
    torch.manual_seed(args.seed)
    wch = VARIANTS[args.variant][1]
    eng = SynthEngine(train_cfg(args.variant), device="cpu")
    model = RegNet(moving_ch=4 if wch else 3, **NET)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    path = os.path.join(OUT, f"stage1_{args.variant}_s{args.seed}.pt")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for it in range(1, args.iters + 1):
        b = eng.sample(1)
        fg = (b["moving_labels"] > 0).float()
        disp, _ = model(net_input(b["moving"], fg, wch), b["fixed"])
        l = lesion_excluded_dice_loss(disp, b["moving_labels"], b["fixed_labels"], b["lesion"], eng.n_labels)
        loss = l + grad_loss(disp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 250 == 0:
            print(f"[{args.variant} s{args.seed}] {it}/{args.iters} dice-loss {l.item():.4f} "
                  f"({(time.time() - t0) / it:.2f}s/it)", flush=True)
    torch.save({"state_dict": model.state_dict(), "wch": wch, "norm": norm_of(args.variant), "variant": args.variant,
                "seed": args.seed, "iters": args.iters}, path)
    print(f"saved {path}")


def load(path):
    ck = torch.load(path)
    m = RegNet(moving_ch=4 if ck["wch"] else 3, **NET)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


# --------------------------------------------------------------------------- test data
def paired_case(eng, ltype, seed):
    """Same anatomy / deformations / contrast / noise, rendered with and without the lesion."""
    torch.manual_seed(seed)
    base = eng._base_labels(1)
    d_fix, d_mov = eng._random_disp(1), eng._random_disp(1)
    lab_fix = warp(base, d_fix, mode="nearest")
    lab_mov = warp(base, d_mov, mode="nearest")
    les_base = SynthEngine._lesions(eng, (base > 0).float())
    les_mov = warp(les_base, d_mov, mode="nearest") * (lab_mov > 0)
    fixed = eng._fixed_image(lab_fix)
    eng.force_lesion_type = ltype
    state = torch.get_rng_state()
    eng._preset = les_mov
    mov_l, lab_m, lesion = eng._moving_images(lab_mov)
    torch.set_rng_state(state)
    eng._preset = torch.zeros_like(les_mov)
    mov_c, _, _ = eng._moving_images(lab_mov)
    eng._preset, eng.force_lesion_type = None, None
    return {"moving": mov_l, "moving_clean": mov_c, "fixed": fixed, "moving_labels": lab_m,
            "fixed_labels": lab_fix, "lesion": lesion,
            "lesion_fixed_true": warp(les_base, d_fix, mode="nearest") * (lab_fix > 0)}


class _PresetEngine(SynthEngine):
    _preset = None

    def _lesions(self, fg):
        return self._preset if self._preset is not None else super()._lesions(fg)


def test_engine():
    # renders raw (unnormalised) channels; each variant normalises them its own way at evaluation
    return _PresetEngine(SynthConfig(shape=SHAPE, n_labels=N_LABELS, lesion_prob=1.0, max_lesions=2,
                                     lesion_radius=(4.0, 10.0), norm_mode="none"), device="cpu")


def prepared(c, norm):
    fg = (c["moving_labels"] > 0).float()
    return normalize(c["moving"], fg, mode=norm), normalize(c["moving_clean"], fg, mode=norm), fg


def test_set(n, seed0=10_000):
    path = os.path.join(OUT, f"testset_n{n}.pt")
    if os.path.isfile(path):
        return torch.load(path)
    eng = test_engine()
    data = {t: [paired_case(eng, t, seed0 + 100 * i + j) for i in range(n) for j in [TYPES.index(t)]]
            for t in TYPES}
    os.makedirs(OUT, exist_ok=True)
    torch.save(data, path)
    return data


# --------------------------------------------------------------------------- eval
def dice(a, b):
    a, b = a.float(), b.float()
    return (2 * (a * b).sum() / (a.sum() + b.sum()).clamp_min(1)).item()


@torch.no_grad()
def evaluate(model, wch, norm, cases):
    keys = ["label_dice", "clean_dice", "lesion_dice", "lesion_vol", "inv_lesion", "inv_peri", "fold_pct"]
    acc = {k: [] for k in keys}
    for c in cases:
        mov, mov_c, fg = prepared(c, norm)
        d_l, _ = model(net_input(mov, fg, wch), c["fixed"])
        d_c, _ = model(net_input(mov_c, fg, wch), c["fixed"])
        acc["label_dice"].append(1 - lesion_excluded_dice_loss(d_l, c["moving_labels"], c["fixed_labels"],
                                                               c["lesion"], N_LABELS).item())
        acc["clean_dice"].append(1 - lesion_excluded_dice_loss(d_c, c["moving_labels"], c["fixed_labels"],
                                                               torch.zeros_like(c["lesion"]), N_LABELS).item())
        true = c["lesion_fixed_true"] > 0
        est = warp(c["lesion"], d_l) > 0.5
        acc["lesion_dice"].append(dice(est, true))
        acc["lesion_vol"].append(est.sum().item() / max(true.sum().item(), 1))
        diff = (d_l - d_c).norm(dim=1, keepdim=True)
        ring = (F.max_pool3d(true.float(), 13, 1, 6) > 0) & ~true & (c["fixed_labels"] > 0)
        acc["inv_lesion"].append(diff[true].mean().item() if true.any() else 0.0)
        acc["inv_peri"].append(diff[ring].mean().item() if ring.any() else 0.0)
        acc["fold_pct"].append(100 * (jacobian_determinant(d_l) <= 0).float().mean().item())
    return {k: (torch.tensor(v).mean().item(), torch.tensor(v).std().item()) for k, v in acc.items()}


def cmd_eval(args):
    data = test_set(args.n_test)
    res_path = os.path.join(OUT, "eval.json")
    res = json.load(open(res_path)) if os.path.isfile(res_path) else {}
    for path in sorted(glob.glob(os.path.join(OUT, "stage1_*.pt"))):
        name = os.path.basename(path)[len("stage1_"):-3]
        if name in res and not args.force:
            continue
        model, ck = load(path)
        res[name] = {t: evaluate(model, ck["wch"], ck["norm"], data[t]) for t in TYPES}
        print(name, json.dumps({t: {k: round(v[0], 4) for k, v in r.items()} for t, r in res[name].items()}),
              flush=True)
        json.dump(res, open(res_path, "w"), indent=1)


# --------------------------------------------------------------------------- stage 2
def cmd_stage2(args):
    torch.manual_seed(0)
    model0, ck = load(os.path.join(OUT, f"stage1_{args.variant}_s0.pt"))
    wch, norm = ck["wch"], ck["norm"]
    data = test_set(args.n_test)
    eng_t = test_engine()
    cohort = [paired_case(eng_t, t, 50_000 + 10 * i + TYPES.index(t)) for i in range(4) for t in TYPES]
    synth = SynthEngine(train_cfg(args.variant), device="cpu")
    w_fns = {"w_restricted": w_restricted, "w_dwi": w_dwi,
             "w_product": lambda m, fg: w_restricted(m, fg) * w_dwi(m, fg)}
    res = {"stage1 only": {t: evaluate(model0, wch, norm, data[t]) for t in TYPES}}
    for wname, fn in w_fns.items():
        torch.manual_seed(0)
        model = copy.deepcopy(model0)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        for it in range(args.ft_iters):
            c = cohort[it % len(cohort)]
            mov, _, fg = prepared(c, norm)
            w = fn(mov, fg)
            disp, _ = model(net_input(mov, fg, wch), c["fixed"])
            loss = weighted_similarity_loss(mov[:, :1], c["fixed"], w, disp, "mind") + 0.05 * grad_loss(disp)
            s = synth.sample(1)
            sfg = (s["moving_labels"] > 0).float()
            d2, _ = model(net_input(s["moving"], sfg, wch), s["fixed"])
            loss = loss + 0.1 * (lesion_excluded_dice_loss(d2, s["moving_labels"], s["fixed_labels"], s["lesion"],
                                                           synth.n_labels) + grad_loss(d2))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        res[f"FT+D {wname}"] = {t: evaluate(model, wch, norm, data[t]) for t in TYPES}
        print(wname, json.dumps({t: {k: round(v[0], 4) for k, v in r.items()}
                                 for t, r in res[f"FT+D {wname}"].items()}), flush=True)
        json.dump(res, open(os.path.join(OUT, f"stage2_{args.variant}.json"), "w"), indent=1)


# --------------------------------------------------------------------------- report
def cmd_report(args):
    res = json.load(open(os.path.join(OUT, "eval.json")))
    keys = ["label_dice", "clean_dice", "lesion_dice", "lesion_vol", "inv_lesion", "inv_peri"]
    lines = []
    variants = sorted({n.rsplit("_s", 1)[0] for n in res}, key=list(VARIANTS).index)
    for t in TYPES + ("mean",):
        lines.append(f"\n[{t}]" + " " * (18 - len(t)) + "".join(f"{k:>13}" for k in keys))
        for v in variants:
            runs = [r for n, r in res.items() if n.rsplit("_s", 1)[0] == v]
            row = []
            for k in keys:
                vals = [r[tt][k][0] for r in runs for tt in (TYPES if t == "mean" else (t,))]
                row.append(sum(vals) / len(vals))
            lines.append(f"{v:18} (n={len(runs)})" + "".join(f"{x:13.4f}" for x in row))
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, "report.txt"), "w").write(txt + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", required=True, choices=list(VARIANTS))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--iters", type=int, default=2000)
    e = sub.add_parser("eval")
    e.add_argument("--n-test", type=int, default=12)
    e.add_argument("--force", action="store_true")
    s = sub.add_parser("stage2")
    s.add_argument("--variant", required=True, choices=list(VARIANTS))
    s.add_argument("--n-test", type=int, default=12)
    s.add_argument("--ft-iters", type=int, default=300)
    sub.add_parser("report")
    args = p.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "stage2": cmd_stage2, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
