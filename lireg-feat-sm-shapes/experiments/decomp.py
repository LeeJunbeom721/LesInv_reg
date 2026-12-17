#!/usr/bin/env python
"""Lesion-explaining registration: explain the lesion signal first, then register the healed image.

Methods (stage 1, synthetic only; same backbone, iterations and synthetic pairs):
  base   current LIReg: lesion-excluded Dice on the lesion image
  cf     base + counterfactual consistency ||phi(lesion) - sg(phi(clean))||^2   (lambda = CF_LAMBDA)
  gen    generic appearance model: an explainer net predicts an additive change delta (3 channels,
         normalised space); the registration net sees  x - delta            (MetaMorph-like delta)
  phys   diffusion-physics appearance model: the explainer predicts (dlogS0, dlogADC) per voxel;
         healed S0 = b0 e^-dlogS0, ADC = ADC e^-dlogADC, DWI = S0 exp(-b ADC)  (2 parameters, physical)

Both explainers are supervised with the exact lesion effect, available only because the synthesis
engine renders every training case twice (with / without the lesion). The healed image is detached
before registration, so phi cannot pull the explainer away from explaining the lesion.

Lesion mixes: "all" = acute + subacute + chronic + random; "ac" = acute + chronic only
(subacute / T2 shine-through held out -> generalisation to an unseen lesion stage).

Evaluation uses the cached paired test set of experiments/t2_shinethrough.py; extra metrics:
  heal_err   mean |healed - clean| in the lesion (normalised units; for base/cf = |lesion - clean|)
  over_heal  mean |healed - input| outside the lesion (explainer touching healthy tissue)
  det_dice   lesion detection Dice of |healed - input| > 0.05 vs the true lesion (moving space)
  stage_acc  stage from the ADC change inside the lesion (< -0.09 acute, > 0.09 chronic, else subacute)

Usage:
  python experiments/decomp.py train --variant phys_all --seed 0
  python experiments/decomp.py eval
  python experiments/decomp.py report
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F

import t2_shinethrough as T2
from lireg import RegNet, SynthConfig
from lireg.losses import grad_loss, lesion_excluded_dice_loss
from lireg.networks import UNet
from lireg.physics import ADC_MAX
from lireg.transforms import jacobian_determinant, warp
from lireg.utils import normalize

OUT = os.path.join(os.path.dirname(__file__), "results", "decomp")
B_VALUE = 1000.0
CF_LAMBDA = 10.0
MIXES = {"all": T2._ALL, "ac": (("acute", 1.0), ("chronic", 1.0))}
VARIANTS = {f"{m}_{x}": (m, x) for x in ("all", "ac") for m in ("base", "cf", "gen", "phys")}
TYPES = T2.TYPES


def norm(x, fg):
    return normalize(x, fg, mode="median")


class Explainer(nn.Module):
    """normalised lesion image (3 ch) -> bounded per-voxel appearance change (k ch), zero at init."""

    def __init__(self, k, bound):
        super().__init__()
        self.unet = UNet(3, (16, 32, 32, 32), (32, 32, 32, 32), (16, 16))
        self.head = nn.Conv3d(self.unet.out_ch, k, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.bound = bound

    def forward(self, x):
        return self.bound * torch.tanh(self.head(self.unet(x)) / self.bound)


def heal_phys(raw, fg, d):
    b0, adc = raw[:, :1], raw[:, 2:3]
    b0h = b0 * torch.exp(-d[:, :1])
    adch = (adc * torch.exp(-d[:, 1:2])).clamp(0, ADC_MAX) * fg
    dwih = b0h * torch.exp(-B_VALUE * adch) * fg
    return norm(torch.cat([b0h, dwih, adch], 1), fg)


def gt_phys(raw_l, raw_c, fg):
    ok = (raw_l > 1e-5) & (raw_c > 1e-5)
    r = torch.where(ok, torch.log(raw_l.clamp_min(1e-5) / raw_c.clamp_min(1e-5)), torch.zeros_like(raw_l))
    r = r.clamp(-2, 2) * fg
    return torch.cat([r[:, :1], r[:, 2:3]], 1)  # (dlogS0, dlogADC)


class Model(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.reg = RegNet(**T2.NET)
        self.expl = Explainer(3, 1.0) if method == "gen" else Explainer(2, 2.0) if method == "phys" else None

    def explain(self, raw, fg):
        """-> (normalised input, healed normalised image, raw explainer output)"""
        x = norm(raw, fg)
        if self.expl is None:
            return x, x, None
        d = self.expl(x)
        if self.method == "gen":
            return x, ((x - d) * fg).clamp(0, 1), d
        return x, heal_phys(raw, fg, d), d


def sample_type(mix, g):
    names = [n for n, _ in mix]
    p = torch.tensor([w for _, w in mix])
    return names[int(torch.multinomial(p / p.sum(), 1, generator=g))]


# --------------------------------------------------------------------------- train
def cmd_train(args):
    method, mix = VARIANTS[args.variant]
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    eng = T2._PresetEngine(SynthConfig(shape=T2.SHAPE, n_labels=T2.N_LABELS, lesion_radius=(2.0, 12.0),
                                       norm_mode="none", lesion_mix=MIXES[mix]), device="cpu")
    model = Model(method)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.variant}_s{args.seed}.pt")
    t0, log = time.time(), {"dice": 0.0, "delta": 0.0, "cf": 0.0}
    for it in range(1, args.iters + 1):
        c = T2.paired_case(eng, sample_type(MIXES[mix], g), 1_000_000 * (args.seed + 1) + it)
        fg = (c["moving_labels"] > 0).float()
        x, healed, d = model.explain(c["moving"], fg)
        loss = 0.0
        if d is not None:
            if method == "gen":
                tgt = x - norm(c["moving_clean"], fg)
                wt = 1 + 9 * (tgt.abs().amax(1, keepdim=True) > 0.02).float()
            else:
                tgt = gt_phys(c["moving"], c["moving_clean"], fg)
                wt = 1 + 9 * (tgt.abs().amax(1, keepdim=True) > 0.05).float()
            l_d = (((d - tgt) ** 2) * wt * fg).sum() / (fg.sum() * d.shape[1])
            loss = loss + 10 * l_d
            log["delta"] += l_d.item()
            healed = healed.detach()
        disp, _ = model.reg(healed, c["fixed"])
        l_dice = lesion_excluded_dice_loss(disp, c["moving_labels"], c["fixed_labels"], c["lesion"], T2.N_LABELS)
        loss = loss + l_dice + grad_loss(disp)
        log["dice"] += l_dice.item()
        if method == "cf":
            with torch.no_grad():
                disp_c, _ = model.reg(norm(c["moving_clean"], fg), c["fixed"])
            l_cf = ((disp - disp_c) ** 2).sum(1).mean()
            loss = loss + CF_LAMBDA * l_cf
            log["cf"] += l_cf.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 250 == 0:
            print(f"[{args.variant} s{args.seed}] {it}/{args.iters} " +
                  " ".join(f"{k} {v / 250:.4f}" for k, v in log.items()) +
                  f" ({(time.time() - t0) / it:.2f}s/it)", flush=True)
            log = {k: 0.0 for k in log}
    torch.save({"state_dict": model.state_dict(), "method": method, "mix": mix, "seed": args.seed,
                "iters": args.iters}, path)
    print(f"saved {path}", flush=True)


def load(path):
    ck = torch.load(path)
    m = Model(ck["method"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, cases, ltype):
    acc = {k: [] for k in ["label_dice", "clean_dice", "lesion_dice", "lesion_vol", "inv_lesion", "inv_peri",
                           "fold_pct", "heal_err", "over_heal", "det_dice", "stage_acc"]}
    for c in cases:
        fg = (c["moving_labels"] > 0).float()
        x_l, h_l, _ = model.explain(c["moving"], fg)
        x_c, h_c, _ = model.explain(c["moving_clean"], fg)
        d_l, _ = model.reg(h_l, c["fixed"])
        d_c, _ = model.reg(h_c, c["fixed"])
        acc["label_dice"].append(1 - lesion_excluded_dice_loss(d_l, c["moving_labels"], c["fixed_labels"],
                                                               c["lesion"], T2.N_LABELS).item())
        acc["clean_dice"].append(1 - lesion_excluded_dice_loss(d_c, c["moving_labels"], c["fixed_labels"],
                                                               torch.zeros_like(c["lesion"]), T2.N_LABELS).item())
        true = c["lesion_fixed_true"] > 0
        est = warp(c["lesion"], d_l) > 0.5
        acc["lesion_dice"].append(T2.dice(est, true))
        acc["lesion_vol"].append(est.sum().item() / max(true.sum().item(), 1))
        diff = (d_l - d_c).norm(dim=1, keepdim=True)
        ring = (F.max_pool3d(true.float(), 13, 1, 6) > 0) & ~true & (c["fixed_labels"] > 0)
        acc["inv_lesion"].append(diff[true].mean().item() if true.any() else 0.0)
        acc["inv_peri"].append(diff[ring].mean().item() if ring.any() else 0.0)
        acc["fold_pct"].append(100 * (jacobian_determinant(d_l) <= 0).float().mean().item())
        les = (c["lesion"] > 0).expand_as(x_l)
        out = (fg > 0).expand_as(x_l) & ~les
        acc["heal_err"].append((h_l - x_c).abs()[les].mean().item() if les.any() else 0.0)
        acc["over_heal"].append((h_l - x_l).abs()[out].mean().item())
        det = (h_l - x_l).abs().mean(1, keepdim=True) > 0.05
        acc["det_dice"].append(T2.dice(det, c["lesion"] > 0))
        ch = (x_l - h_l)[:, 2:3][c["lesion"] > 0].mean().item() if (c["lesion"] > 0).any() else 0.0
        pred = "acute" if ch < -0.09 else "chronic" if ch > 0.09 else "subacute"
        acc["stage_acc"].append(float(pred == ltype))
    return {k: (torch.tensor(v).mean().item(), torch.tensor(v).std().item()) for k, v in acc.items()}


def cmd_eval(args):
    data = T2.test_set(args.n_test)
    res_path = os.path.join(OUT, "eval.json")
    res = json.load(open(res_path)) if os.path.isfile(res_path) else {}
    for path in sorted(glob.glob(os.path.join(OUT, "*_s*.pt"))):
        name = os.path.basename(path)[:-3]
        if name in res and not args.force:
            continue
        model, _ = load(path)
        res[name] = {t: evaluate(model, data[t], t) for t in TYPES}
        print(name, json.dumps({t: {k: round(v[0], 4) for k, v in r.items()} for t, r in res[name].items()}),
              flush=True)
        json.dump(res, open(res_path, "w"), indent=1)


KEYS = ["label_dice", "lesion_dice", "lesion_vol", "inv_lesion", "inv_peri", "heal_err", "over_heal",
        "det_dice", "stage_acc"]


def cmd_report(args):
    res = json.load(open(os.path.join(OUT, "eval.json")))
    lines = []
    variants = sorted({n.rsplit("_s", 1)[0] for n in res}, key=list(VARIANTS).index)
    for t in TYPES + ("mean",):
        lines.append(f"\n[{t}]" + " " * (15 - len(t)) + "".join(f"{k[:11]:>12}" for k in KEYS))
        for v in variants:
            runs = [r for n, r in res.items() if n.rsplit("_s", 1)[0] == v]
            row = [sum(r[tt][k][0] for r in runs for tt in (TYPES if t == "mean" else (t,)))
                   / (len(runs) * (3 if t == "mean" else 1)) for k in KEYS]
            lines.append(f"{v:11} (n={len(runs)})" + "".join(f"{x:12.4f}" for x in row))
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
    sub.add_parser("report")
    args = p.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
