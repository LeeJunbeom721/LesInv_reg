"""Inference: one forward pass, then warp DWI / ADC / lesion mask to template space with phi.

No lesion mask, ground-truth deformation or manual intervention is needed to *compute* phi;
the lesion mask (if given) is only carried along.
"""
from __future__ import annotations

import numpy as np
import torch

from .networks import RegNet
from .transforms import jacobian_determinant, warp
from .utils import normalize, to_tensor


def network_inputs(vols: dict, template: np.ndarray, device="cpu", norm_mode: str = "median"):
    """Normalised (moving [b0, DWI, ADC], fixed template) tensors on the template grid."""
    mask = to_tensor(vols["brainmask"], device)
    moving = torch.cat([to_tensor(vols[k], device) for k in ("b0", "dwi", "adc")], 1)
    moving = normalize(moving, mask, mode=norm_mode)
    tmpl = to_tensor(template, device)
    fixed = normalize(tmpl, (tmpl > 0).float())
    return moving, fixed


@torch.no_grad()
def register(model: RegNet, vols: dict, template: np.ndarray, device="cpu", norm_mode: str = "median") -> dict:
    """norm_mode must match training: use networks.checkpoint_norm_mode(ckpt)."""
    model.eval()
    moving, fixed = network_inputs(vols, template, device, norm_mode)
    disp, _ = model(moving, fixed)
    out = {}
    for k in ("dwi", "adc", "b0", "w"):
        if k in vols:
            out[k] = warp(to_tensor(vols[k], device), disp)[0, 0].cpu().numpy()
    for k in ("lesion", "brainmask"):
        if k in vols:
            out[k] = (warp(to_tensor(vols[k], device), disp)[0, 0] > 0.5).float().cpu().numpy()
    jac = jacobian_determinant(disp)[0, 0]
    out["disp"] = disp[0].permute(1, 2, 3, 0).cpu().numpy()  # (X, Y, Z, 3) voxel units
    out["jacobian"] = jac.cpu().numpy()
    out["stats"] = {"folding_fraction": float((jac <= 0).float().mean()),
                    "jacobian_min": float(jac.min()), "jacobian_max": float(jac.max())}
    return out
