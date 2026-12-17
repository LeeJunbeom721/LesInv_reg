"""Spatial transforms: warping, SVF integration (scaling & squaring), smooth noise, blur.

Convention
----------
Tensors are (B, C, D, H, W). A displacement field ``disp`` has 3 channels, channel ``i``
being the displacement (in voxels) along spatial dim ``i`` (D, H, W). Warping is a *pull*:
``out(x) = src(x + disp(x))``. When volumes come from NIfTI arrays (i, j, k), D/H/W = i/j/k,
so after affine alignment to MNI (RAS): dim 0 = L-R, dim 1 = P-A (typical EPI phase-encode),
dim 2 = I-S (slice direction).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def identity_grid(shape: Sequence[int], device=None, dtype=torch.float32) -> torch.Tensor:
    vecs = [torch.arange(s, device=device, dtype=dtype) for s in shape]
    return torch.stack(torch.meshgrid(*vecs, indexing="ij"))  # (3, D, H, W)


def warp(src: torch.Tensor, disp: torch.Tensor, mode: str = "bilinear",
         padding_mode: str = "zeros") -> torch.Tensor:
    """Pull-warp ``src`` (B, C, *S) with voxel displacement ``disp`` (B, 3, *S)."""
    shape = disp.shape[2:]
    if src.shape[0] == 1 and disp.shape[0] > 1:
        src = src.expand(disp.shape[0], *src.shape[1:])
    is_int = not torch.is_floating_point(src)
    src_f = src.to(disp.dtype) if is_int else src
    grid = identity_grid(shape, disp.device, disp.dtype).unsqueeze(0) + disp
    scale = torch.tensor([2.0 / max(s - 1, 1) for s in shape], device=disp.device,
                         dtype=disp.dtype).view(1, 3, 1, 1, 1)
    grid = (grid * scale - 1.0).permute(0, 2, 3, 4, 1).flip(-1)  # grid_sample wants (x=W, y=H, z=D)
    out = F.grid_sample(src_f, grid, mode=mode, padding_mode=padding_mode, align_corners=True)
    return out.round().to(src.dtype) if is_int else out


def integrate_svf(svf: torch.Tensor, steps: int = 7) -> torch.Tensor:
    """Scaling and squaring: exp(v) for a stationary velocity field -> diffeomorphic displacement."""
    disp = svf / (2 ** steps)
    for _ in range(steps):
        disp = disp + warp(disp, disp, padding_mode="border")
    return disp


def resize_disp(disp: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Resample a displacement field to ``size`` and rescale its voxel units accordingly."""
    old = disp.shape[2:]
    size = tuple(int(s) for s in size)
    if tuple(old) == size:
        return disp
    out = F.interpolate(disp, size=size, mode="trilinear", align_corners=True)
    scale = torch.tensor([(n - 1) / max(o - 1, 1) for n, o in zip(size, old)],
                         device=disp.device, dtype=disp.dtype).view(1, 3, 1, 1, 1)
    return out * scale


def jacobian_determinant(disp: torch.Tensor) -> torch.Tensor:
    """det(I + grad u) for disp (B, 3, D, H, W) -> (B, 1, D, H, W)."""
    g = [torch.gradient(disp[:, i], dim=(1, 2, 3)) for i in range(3)]  # g[i][j] = d u_i / d x_j
    J = [[g[i][j] + (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
           - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
           + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
    return det.unsqueeze(1)


def smooth_noise(batch: int, channels: int, shape: Sequence[int], factor: float,
                 std=1.0, device=None) -> torch.Tensor:
    """Gaussian noise drawn on a grid ``factor`` times coarser, trilinearly upsampled to ``shape``.

    ``std`` may be a float or a (B,) tensor (per-sample std).
    """
    low = [max(2, int(math.ceil(s / factor))) for s in shape]
    n = torch.randn(batch, channels, *low, device=device)
    if torch.is_tensor(std):
        n = n * std.view(-1, 1, 1, 1, 1).to(n)
    else:
        n = n * std
    return F.interpolate(n, size=tuple(shape), mode="trilinear", align_corners=True)


def _gauss1d(sigma: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma) -> torch.Tensor:
    """Separable Gaussian blur of (B, C, D, H, W). ``sigma``: float or per-axis triple (voxels)."""
    if not isinstance(sigma, (tuple, list)):
        sigma = (sigma,) * 3
    C = x.shape[1]
    for axis, s in enumerate(sigma):
        if s is None or s <= 1e-3:
            continue
        k = _gauss1d(float(s), x.device, x.dtype)
        r = (k.numel() - 1) // 2
        kshape = [1, 1, 1]
        kshape[axis] = k.numel()
        weight = k.view(1, 1, *kshape).repeat(C, 1, 1, 1, 1)
        pad = [0, 0, 0, 0, 0, 0]  # F.pad order: W, H, D
        pad[2 * (2 - axis)] = r
        pad[2 * (2 - axis) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), weight, groups=C)
    return x
