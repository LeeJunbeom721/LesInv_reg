#!/usr/bin/env python
"""Can lesion-induced registration bias be measured WITHOUT ground truth, from view disagreement?

Idea: one DWI acquisition gives several views of the same geometry -- b0 (S0), DWI (S0*exp(-b ADC)) and
ADC. Anatomy is shared by all views; the lesion looks different in each (acute: b0 mildly up, DWI up, ADC
down; shine-through: b0/DWI up, ADC normal; chronic: b0 up, DWI ~iso, ADC up). If each view is registered
separately, the true map is the same for all, so any disagreement between views localised at the lesion is
lesion-induced bias that differs between views. On real patients this is observable; the true bias is not.

Validation on dummy data (paired renders with/without the lesion give the true bias):
  bias        mean |phi_v(lesion) - phi_v(clean)| over lesion + ring, averaged over views   (true, hidden)
  visible     mean |bias_a - bias_b| over lesion + ring, averaged over view pairs           (bias the metric can see)
  vdis        observable: view disagreement |phi_a - phi_b| at lesion+ring minus far from the lesion
  vdis_clean  the same quantity on the lesion-free render (should be ~0 if the far-field baseline is right)
  corr        Pearson r(vdis, bias) over the test cases

Two training regimes per view (single-channel RegNet, SynthMorph-style, median normalisation):
  none : no lesions in training (expected: larger bias)     les : typed+random lesions (smaller bias)
The metric is useful if (1) corr is high and (2) it ranks none > les like the true bias does.

Usage:
  python experiments/views.py train --variant adc_les --seed 0
  python experiments/views.py eval
  python experiments/views.py report
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F

import t2_shinethrough as T2
from lireg import RegNet, SynthConfig, SynthEngine
from lireg.losses import grad_loss, lesion_excluded_dice_loss
from lireg.utils import normalize

OUT = os.path.join(os.path.dirname(__file__), "results", "views")
VIEWS = {"s0": 0, "dwi": 1, "adc": 2}
REGIMES = {"none": dict(lesion_prob=0.0), "les": dict(lesion_mix=T2._ALL)}
VARIANTS = {f"{v}_{r}": (v, r) for r in REGIMES for v in VIEWS}


def cmd_train(args):
    view, regime = VARIANTS[args.variant]
    ch = VIEWS[view]
    torch.manual_seed(args.seed)
    eng = SynthEngine(SynthConfig(shape=T2.SHAPE, n_labels=T2.N_LABELS, lesion_radius=(2.0, 12.0),
                                  norm_mode="median", **REGIMES[regime]), device="cpu")
    model = RegNet(moving_ch=1, **T2.NET)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.variant}_s{args.seed}.pt")
    t0, acc = time.time(), 0.0
    for it in range(1, args.iters + 1):
        b = eng.sample(1)
        disp, _ = model(b["moving"][:, ch:ch + 1], b["fixed"])
        l = lesion_excluded_dice_loss(disp, b["moving_labels"], b["fixed_labels"], b["lesion"], eng.n_labels)
        loss = l + grad_loss(disp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc += l.item()
        if it % 250 == 0:
            print(f"[{args.variant} s{args.seed}] {it}/{args.iters} dice-loss {acc / 250:.4f} "
                  f"({(time.time() - t0) / it:.2f}s/it)", flush=True)
            acc = 0.0
    torch.save({"state_dict": model.state_dict(), "view": view, "regime": regime, "seed": args.seed,
                "iters": args.iters}, path)
    print(f"saved {path}", flush=True)


def load(path):
    ck = torch.load(path)
    m = RegNet(moving_ch=1, **T2.NET)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def pearson(x, y):
    x, y = torch.tensor(x), torch.tensor(y)
    x, y = x - x.mean(), y - y.mean()
    return (x * y).sum().item() / max((x.norm() * y.norm()).item(), 1e-12)


@torch.no_grad()
def eval_regime(models, cases):
    """models: view -> RegNet. Returns per-case lists of bias / visible / vdis / vdis_clean."""
    rows = {k: [] for k in ("bias", "visible", "vdis", "vdis_clean")}
    for c in cases:
        fg = (c["moving_labels"] > 0).float()
        mov = normalize(c["moving"], fg, mode="median")
        mov_c = normalize(c["moving_clean"], fg, mode="median")
        d_l, d_c = {}, {}
        for v, m in models.items():
            ch = VIEWS[v]
            d_l[v], _ = m(mov[:, ch:ch + 1], c["fixed"])
            d_c[v], _ = m(mov_c[:, ch:ch + 1], c["fixed"])
        true = c["lesion_fixed_true"] > 0
        brain = c["fixed_labels"] > 0
        near = (F.max_pool3d(true.float(), 13, 1, 6) > 0) & brain
        far = ~(F.max_pool3d(true.float(), 25, 1, 12) > 0) & brain
        if not near.any() or not far.any():
            continue
        nrm = lambda d: d.norm(dim=1, keepdim=True)
        rows["bias"].append(sum(nrm(d_l[v] - d_c[v])[near].mean().item() for v in models) / len(models))
        pairs = list(itertools.combinations(models, 2))
        vis, vd, vdc = [], [], []
        for a, b in pairs:
            vis.append(nrm((d_l[a] - d_c[a]) - (d_l[b] - d_c[b]))[near].mean().item())
            dl, dc = nrm(d_l[a] - d_l[b]), nrm(d_c[a] - d_c[b])
            vd.append(dl[near].mean().item() - dl[far].mean().item())
            vdc.append(dc[near].mean().item() - dc[far].mean().item())
        rows["visible"].append(sum(vis) / len(vis))
        rows["vdis"].append(sum(vd) / len(vd))
        rows["vdis_clean"].append(sum(vdc) / len(vdc))
    return rows


def cmd_eval(args):
    data = T2.test_set(args.n_test)
    res = {}
    for regime in REGIMES:
        models = {v: load(os.path.join(OUT, f"{v}_{regime}_s{args.seed}.pt")) for v in VIEWS}
        res[regime] = {t: eval_regime(models, data[t]) for t in T2.TYPES}
        print(regime, {t: {k: round(sum(v) / len(v), 4) for k, v in r.items()} for t, r in res[regime].items()},
              flush=True)
    json.dump(res, open(os.path.join(OUT, "eval.json"), "w"), indent=1)


def cmd_report(args):
    res = json.load(open(os.path.join(OUT, "eval.json")))
    mean = lambda v: sum(v) / len(v)
    lines = []
    for t in list(T2.TYPES) + ["all"]:
        lines.append(f"\n[{t}]       bias    visible   vis/bias    vdis   vdis_clean   corr(vdis,bias)")
        for regime, r in res.items():
            rr = r[t] if t != "all" else {k: sum((r[x][k] for x in T2.TYPES), []) for k in r[T2.TYPES[0]]}
            lines.append(f"{regime:8s}  {mean(rr['bias']):7.4f}  {mean(rr['visible']):7.4f}  "
                         f"{mean(rr['visible']) / max(mean(rr['bias']), 1e-9):8.2f}  {mean(rr['vdis']):7.4f}  "
                         f"{mean(rr['vdis_clean']):9.4f}  {pearson(rr['vdis'], rr['bias']):12.3f}")
    # pooled over regimes: does vdis rank cases/methods like the true bias?
    pool = {k: sum((res[g][t][k] for g in res for t in T2.TYPES), []) for k in ("bias", "vdis", "visible")}
    lines.append(f"\npooled corr(vdis,bias) = {pearson(pool['vdis'], pool['bias']):.3f}   "
                 f"corr(visible,bias) = {pearson(pool['visible'], pool['bias']):.3f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, "report.txt"), "w").write(txt + "\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--iters", type=int, default=1500)
    for name in ("eval", "report"):
        e = sub.add_parser(name)
        e.add_argument("--n-test", type=int, default=12)
        e.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
