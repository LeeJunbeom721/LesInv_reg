"""Module 2: registration network.

VoxelMorph-style U-Net that predicts a stationary velocity field (SVF) from
[synthetic b0, DWI, ADC] (moving) + template (fixed); the SVF is integrated by scaling and
squaring into a diffeomorphic displacement. The backbone is deliberately plain - the framework's
contribution is in the inputs and training scheme, so any backbone (e.g. TransMorph) can be
swapped in as long as it maps (B, C, *S) -> (B, F, *S).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import integrate_svf, resize_disp, warp


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__(nn.Conv3d(cin, cout, 3, stride, 1), nn.LeakyReLU(0.2))


class UNet(nn.Module):
    def __init__(self, in_ch: int, enc=(16, 32, 32, 32), dec=(32, 32, 32, 32), extra=(16, 16)):
        super().__init__()
        assert len(dec) == len(enc)
        self.down = nn.ModuleList()
        prev, skip_ch = in_ch, [in_ch]
        for nf in enc:
            self.down.append(ConvBlock(prev, nf, stride=2))
            prev = nf
            skip_ch.append(nf)
        self.up = nn.ModuleList()
        for i, nf in enumerate(dec):
            self.up.append(ConvBlock(prev, nf))
            prev = nf + skip_ch[-(i + 2)]
        self.extra = nn.ModuleList()
        for nf in extra:
            self.extra.append(ConvBlock(prev, nf))
            prev = nf
        self.out_ch = prev
        self.multiple = 2 ** len(enc)

    def forward(self, x):
        skips = [x]
        for blk in self.down:
            x = blk(x)
            skips.append(x)
        for i, blk in enumerate(self.up):
            x = blk(x)
            x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
            x = torch.cat([x, skips[-(i + 2)]], 1)
        for blk in self.extra:
            x = blk(x)
        return x


class RegNet(nn.Module):
    """moving (B, 3, *S) = [b0_syn, DWI, ADC] (normalised), fixed (B, 1, *S) template.

    Returns (disp, svf): disp is the diffeomorphic voxel displacement on the fixed grid such that
    ``warp(moving, disp)`` is aligned to the template.
    """

    def __init__(self, moving_ch: int = 3, fixed_ch: int = 1, enc=(16, 32, 32, 32),
                 dec=(32, 32, 32, 32), extra=(16, 16), int_steps: int = 7, int_downsize: int = 2):
        super().__init__()
        self.config = dict(moving_ch=moving_ch, fixed_ch=fixed_ch, enc=list(enc), dec=list(dec),
                           extra=list(extra), int_steps=int_steps, int_downsize=int_downsize)
        self.unet = UNet(moving_ch + fixed_ch, enc, dec, extra)
        self.flow = nn.Conv3d(self.unet.out_ch, 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, 0.0, 1e-5)
        nn.init.zeros_(self.flow.bias)
        self.int_steps = int_steps
        self.int_downsize = int_downsize

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor):
        shape = moving.shape[2:]
        x = torch.cat([moving, fixed], 1)
        m = self.unet.multiple
        pad = []
        for s in reversed(shape):  # F.pad order: last dim first
            pad += [0, int(math.ceil(s / m) * m - s)]
        x = F.pad(x, pad)
        flow = self.flow(self.unet(x))[..., :shape[0], :shape[1], :shape[2]]
        if self.int_downsize > 1:
            low = [int(math.ceil(s / self.int_downsize)) for s in shape]
            svf = resize_disp(flow, low)
        else:
            svf = flow
        disp = integrate_svf(svf, self.int_steps) if self.int_steps > 0 else svf
        disp = resize_disp(disp, shape)
        return disp, svf

    @staticmethod
    def warp(img: torch.Tensor, disp: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
        return warp(img, disp, mode=mode)


def save_checkpoint(path, model: RegNet, optimizer=None, step: int = 0, extra: dict | None = None):
    torch.save({"config": model.config, "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "step": step, "extra": extra or {}}, path)


def checkpoint_norm_mode(ckpt: dict) -> str:
    """Moving-channel normalisation the checkpoint was trained with (old checkpoints: percentile)."""
    return ckpt.get("extra", {}).get("args", {}).get("norm_mode", "percentile")


def load_model(path, device="cpu") -> tuple[RegNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = RegNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt
