"""Module 4: losses.

Stage 1 (synthetic only): label-overlap Dice excluding lesion voxels + smoothness.
Stage 2 (real DWI/ADC, unsupervised, optional): w(x)-weighted MIND or LNCC + smoothness.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import warp


# ------------------------------------------------------------------ stage 1
def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None = None,
                   include_background: bool = False, eps: float = 1e-5) -> torch.Tensor:
    """pred/target (B, K, *S) soft one-hot; valid (B, 1, *S) restricts the overlap computation."""
    if valid is not None:
        pred, target = pred * valid, target * valid
    if not include_background:
        pred, target = pred[:, 1:], target[:, 1:]
    dims = (2, 3, 4)
    inter = 2 * (pred * target).sum(dims)
    denom = pred.sum(dims) + target.sum(dims)
    dice = (inter + eps) / (denom + eps)
    present = (target.sum(dims) > 0).float()
    return 1 - (dice * present).sum() / present.sum().clamp_min(1)


def lesion_excluded_dice_loss(disp, moving_labels, fixed_labels, lesion, n_labels: int, fov=None):
    """Dice between warped moving labels and fixed labels, ignoring voxels that map to a lesion
    or, if ``fov`` (moving space, 1 = imaged) is given, outside the moving image's field of view.

    The validity mask is warped with a detached field so the network cannot lower the loss by
    "growing" the lesion region in template space. Excluding the unimaged part means nothing is
    gained by stretching imaged anatomy into it (a partially covered brain is not inflated).
    """
    mov = F.one_hot(moving_labels[:, 0].long(), n_labels).permute(0, 4, 1, 2, 3).float()
    fix = F.one_hot(fixed_labels[:, 0].long(), n_labels).permute(0, 4, 1, 2, 3).float()
    keep = 1.0 - lesion.float()
    if fov is not None:
        keep = keep * fov.float()
    valid = warp(keep, disp.detach())
    return soft_dice_loss(warp(mov, disp), fix, valid)


def grad_loss(disp: torch.Tensor) -> torch.Tensor:
    """Diffusion regulariser: mean squared spatial gradient of the displacement."""
    dx = disp[:, :, 1:] - disp[:, :, :-1]
    dy = disp[:, :, :, 1:] - disp[:, :, :, :-1]
    dz = disp[:, :, :, :, 1:] - disp[:, :, :, :, :-1]
    return (dx.pow(2).mean() + dy.pow(2).mean() + dz.pow(2).mean()) / 3


# ------------------------------------------------------------------ stage 2
def _wmean(x: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    if weight is None:
        return x.mean()
    weight = weight.expand_as(x)
    return (x * weight).sum() / weight.sum().clamp_min(1e-6)


def lncc_loss(I: torch.Tensor, J: torch.Tensor, weight: torch.Tensor | None = None,
              win: int = 9, eps: float = 1e-5) -> torch.Tensor:
    """Negative local (squared) NCC, optionally weighted voxel-wise by ``weight``."""
    pool = lambda x: F.avg_pool3d(x, win, stride=1, padding=win // 2, count_include_pad=False)
    mu_i, mu_j = pool(I), pool(J)
    cross = pool(I * J) - mu_i * mu_j
    var_i = (pool(I * I) - mu_i ** 2).clamp_min(0)
    var_j = (pool(J * J) - mu_j ** 2).clamp_min(0)
    cc = cross ** 2 / (var_i * var_j + eps)
    return -_wmean(cc, weight)


def _pdist_squared(x):
    xx = (x ** 2).sum(1)
    d = xx.unsqueeze(2) + xx.unsqueeze(1) - 2 * torch.bmm(x.permute(0, 2, 1), x)
    return d.clamp_min(0)


def mind_ssc(img: torch.Tensor, radius: int = 2, dilation: int = 2) -> torch.Tensor:
    """MIND-SSC descriptor (Heinrich et al. 2013) of a single-channel volume -> (B, 12, *S)."""
    dev, dt = img.device, img.dtype
    six = torch.tensor([[0, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 2], [2, 1, 1], [1, 2, 1]],
                       device=dev, dtype=torch.long)
    dist = _pdist_squared(six.t().unsqueeze(0).float()).squeeze(0)
    x, y = torch.meshgrid(torch.arange(6, device=dev), torch.arange(6, device=dev), indexing="ij")
    mask = (x > y).reshape(-1) & (dist == 2).reshape(-1)
    s1 = six.unsqueeze(1).repeat(1, 6, 1).reshape(-1, 3)[mask]
    s2 = six.unsqueeze(0).repeat(6, 1, 1).reshape(-1, 3)[mask]
    m1 = torch.zeros(12, 1, 3, 3, 3, device=dev, dtype=dt)
    m2 = torch.zeros(12, 1, 3, 3, 3, device=dev, dtype=dt)
    ar = torch.arange(12, device=dev)
    m1.view(-1)[ar * 27 + s1[:, 0] * 9 + s1[:, 1] * 3 + s1[:, 2]] = 1
    m2.view(-1)[ar * 27 + s2[:, 0] * 9 + s2[:, 1] * 3 + s2[:, 2]] = 1
    pad1, pad2 = nn.ReplicationPad3d(dilation), nn.ReplicationPad3d(radius)
    p = pad1(img)
    ssd = F.avg_pool3d(pad2((F.conv3d(p, m1, dilation=dilation) - F.conv3d(p, m2, dilation=dilation)) ** 2),
                       radius * 2 + 1, stride=1)
    mind = ssd - ssd.min(1, keepdim=True)[0]
    var = mind.mean(1, keepdim=True)
    vm = var.mean().item() + 1e-6  # guard against flat images (var == 0)
    var = var.clamp(vm * 1e-3, vm * 1e3)
    mind = torch.exp(-mind / var)
    return mind[:, torch.tensor([6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3], device=dev)]


def mind_loss(I: torch.Tensor, J: torch.Tensor, weight: torch.Tensor | None = None,
              radius: int = 2, dilation: int = 2) -> torch.Tensor:
    d = (mind_ssc(I, radius, dilation) - mind_ssc(J, radius, dilation)).pow(2).mean(1, keepdim=True)
    return _wmean(d, weight)


def weighted_similarity_loss(moving: torch.Tensor, fixed: torch.Tensor, w: torch.Tensor,
                             disp: torch.Tensor, sim: str = "mind", detach_weight: bool = True) -> torch.Tensor:
    """Stage-2 similarity: dissimilarity of warp(moving, phi) vs template, weighted by w(x).

    ``w`` lives on the moving (subject) grid, so it is carried to template space with the same phi,
    but with a *detached* field: otherwise the network could lower the weighted mean by sliding
    low-w (lesion) regions onto badly aligned areas instead of improving the alignment - the same
    shortcut that the stage-1 lesion mask blocks. ``detach_weight=False`` exists only for the
    ablation in experiments/detach_ablation.py.
    """
    warped = warp(moving, disp)
    weight = warp(w, disp.detach() if detach_weight else disp) * (fixed > 0).float()
    fn = mind_loss if sim == "mind" else lncc_loss
    return fn(warped, fixed, weight)


def lesion_volume_loss(disp: torch.Tensor, w: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Volume-preservation prior where w(x) is low: mean over (1 - w) of (log det J)^2.

    Counteracts the stage-2 failure mode in which a template-absent lesion is compressed so that
    its signal disappears from the similarity term. The region is warped with a detached field.
    """
    from .transforms import jacobian_determinant
    region = warp(1.0 - w, disp.detach())  # warp (1 - w), so outside the FOV counts as non-lesion
    logj = torch.log(jacobian_determinant(disp).clamp_min(eps))
    return (region * logj ** 2).sum() / region.sum().clamp_min(1.0)
