"""Module 3: synthesis engine (training-data generator, runs on GPU every iteration).

From a label map (random shapes or a brain segmentation) it generates, per iteration:

* fixed  : contrast-randomised single-channel "template" image (+ its labels)
* moving : physically consistent [b0_syn, DWI, ADC] built from per-label random S0 / ADC
           -> contrast-agnostic training
* lesion : random blobs with *joint* DWI-up / ADC-down contrast at the same location. The lesion
           voxels are excluded from the label-overlap loss, so lesion invariance is a property of
           the data-generation rule rather than an explicit training objective.
* DWI degradations: anisotropic slice PSF (z, ~5 mm), EPI distortion along phase encode
           (displacement + Jacobian intensity pile-up), bias field, Rician noise.

The moving channels are produced through the *same* physics module used at inference time
(ADC = ln(b0/DWI)/b from the degraded images, then b0_syn = DWI exp(b ADC)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .physics import ADC_MAX, synth_b0
from .transforms import (gaussian_blur, identity_grid, integrate_svf, smooth_noise, warp)
from .utils import normalize


# named lesion-type mixtures (CLI --lesion-mix); weights are relative
LESION_MIXES = {
    "acute": (("acute", 1.0),),
    "typed": (("acute", 1.0), ("subacute", 1.0), ("chronic", 1.0)),
    "typed+random": (("acute", 1.0), ("subacute", 1.0), ("chronic", 1.0), ("random", 1.0)),
}


@dataclass
class SynthConfig:
    shape: Sequence[int] = (160, 192, 160)
    # random-shape label maps (used when no segmentation maps are given)
    n_labels: int = 16                 # including background (0)
    label_res: float = 12.0            # coarseness of label noise (voxels)
    # random anatomy deformation applied independently to fixed / moving
    def_std: float = 3.0               # max SVF std (voxels)
    def_res: float = 16.0
    # SynthMorph shape model (Hoffmann et al. 2022; the authors' demo as ported in matt-kh/synthmorph-torch)
    shape_model: str = "lireg"         # "lireg": noise shapes inside an ellipsoidal brain outline
                                       # "synthmorph": sm-shapes label maps filling the whole volume
    sm_num_labels: int = 16
    sm_num_maps: int = 40              # label maps generated once and reused (demo / SMShapesDataset)
    sm_noise_scales: tuple = (32, 64)  # draw_perlin scales of the J noise images
    sm_noise_std: float = 1.0
    sm_warp_scales: tuple = (16, 32, 64)  # each noise image warped by its own displacement (voxels)
    sm_warp_std: float = 16.0
    sm_flip: bool = True               # flip the map along a random subset of axes (generators.synthmorph)
    pair_warp: str = "lireg"           # "synthmorph": labels_to_image warp (SVF at half res, 5 steps, x2)
    sm_pair_warp_res: tuple = (8, 16, 32)
    sm_pair_warp_std: float = 3.0
    fixed_model: str = "lireg"         # "synthmorph": labels_to_image intensities for the fixed image
    sm_zero_background: float = 0.2
    sm_blur_std: float = 1.0
    sm_bias_res: float = 40.0
    sm_bias_std: float = 0.3
    sm_gamma_std: float = 0.25
    # partial coverage of the moving image (SynthMorph 2024 crops its label maps); off by default
    crop_prob: float = 0.0             # probability of blanking a slab of the moving image
    crop_max_frac: float = 0.3         # max fraction of the axis removed (split over one or both ends)
    crop_axes: tuple = (2,)            # axes that may be cropped (2 = inferior-superior after MNI alignment)
    # physics
    b_value: float = 1000.0
    adc_max: float = ADC_MAX
    adc_range: tuple = (0.1e-3, 3.2e-3)  # per-label ADC (mm^2/s)
    s0_range: tuple = (0.1, 1.0)         # per-label S0
    texture_std: float = 0.1
    # lesions
    lesion_prob: float = 0.8
    max_lesions: int = 3
    lesion_radius: tuple = (2.0, 20.0)   # voxels (per axis)
    # lesion contrast types, as multiplicative factors on the local ADC and S0 (T2-weighted signal):
    #   acute    : restricted diffusion          DWI up, ADC down
    #   subacute : pseudonormalised / T2 shine-through  DWI up (via S0), ADC ~ normal
    #   chronic  : encephalomalacia, CSF-like     ADC up, S0 up, DWI ~ iso/low
    #   random   : any combination (log-uniform ADC factor, uniform S0 factor)
    lesion_mix: tuple = LESION_MIXES["typed+random"]  # (type, weight) pairs, drawn per sample
    lesion_adc_factor: tuple = (0.3, 0.7)      # acute
    lesion_s0_factor: tuple = (1.0, 1.6)       # acute (mild T2 prolongation)
    subacute_adc_factor: tuple = (0.85, 1.15)
    subacute_s0_factor: tuple = (1.3, 2.0)
    chronic_adc_factor: tuple = (1.8, 3.5)
    chronic_s0_factor: tuple = (1.5, 2.5)
    random_adc_factor: tuple = (0.3, 3.5)      # log-uniform
    random_s0_factor: tuple = (0.7, 2.5)
    # EPI distortion along phase-encode axis
    epi_prob: float = 0.9
    epi_max_shift: float = 4.0         # voxels
    epi_res: float = 12.0
    pe_axes: tuple = (1,)              # dim 1 = P-A after MNI alignment
    # anisotropic slice PSF
    psf_prob: float = 0.9
    slice_axis: int = 2
    slice_mm: tuple = (4.0, 6.0)
    voxel_mm: float = 1.0
    # bias + noise
    bias_prob: float = 0.8
    bias_std: float = 0.3
    bias_res: float = 32.0
    noise_std: tuple = (0.005, 0.05)   # Rician sigma relative to S0 in [0, 1]
    # fixed-image contrast randomisation
    fixed_noise_std: float = 0.05
    fixed_blur_max: float = 1.0
    fixed_gamma_std: float = 0.25
    flip_prob: float = 0.5             # L-R flip of segmentation-based label maps (label_flip="lr")
    # segmentation label maps (--label-maps): how a training pair is drawn
    pair_subjects: str = "same"        # "same": one map deformed twice; "different": two maps (SynthMorph
                                       # sm-brains, generators.synthmorph same_subj=False)
    label_flip: str = "lr"             # "lr": flip_prob along axis 0; "axes": random subset of axes,
                                       # identical for both maps of the pair (generators.synthmorph flip=True)
    norm_mode: str = "median"          # moving-channel normalisation: median (robust to bright lesions) | percentile | none


def _u(lo, hi, size, device):
    return lo + (hi - lo) * torch.rand(size, device=device)


def _gather(values: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """values (B, K), labels (B, 1, *S) long -> (B, 1, *S)."""
    B = labels.shape[0]
    return values.gather(1, labels.reshape(B, -1)).view_as(labels).to(values.dtype)


def _perlin(B: int, C: int, shape, scales, std: float, device) -> torch.Tensor:
    """neurite draw_perlin: Gaussian noise drawn at shape / scale for each scale, upsampled and summed.
    Called with modulate=None, draw_perlin sets min_std = max_std, so the std is always ``std``."""
    return sum(smooth_noise(B, C, shape, float(sc), std=std, device=device) for sc in scales)


def _rician(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s = sigma.view(-1, 1, 1, 1, 1)
    return torch.sqrt((x + s * torch.randn_like(x)) ** 2 + (s * torch.randn_like(x)) ** 2)


class SynthEngine:
    def __init__(self, cfg: SynthConfig | None = None, label_maps: Sequence[np.ndarray] | None = None,
                 device="cuda"):
        self.cfg = cfg or SynthConfig()
        self.device = torch.device(device)
        self.shape = tuple(int(s) for s in self.cfg.shape)
        self.label_maps = None
        if label_maps:
            uniq = np.unique(np.concatenate([np.unique(m) for m in label_maps]))
            lut = np.zeros(int(uniq.max()) + 1, dtype=np.int64)
            lut[uniq.astype(np.int64)] = np.arange(len(uniq))  # 0 stays background if present
            small = np.uint8 if len(uniq) < 256 else np.int16   # one compact map at a time (memory)
            maps = [lut[_center_crop_pad(m, self.shape)].astype(small) for m in label_maps]
            self.label_maps = torch.from_numpy(np.stack(maps))
            self.n_labels = len(uniq)
        self.sm_maps = None
        if self.label_maps is None and self.cfg.shape_model == "synthmorph":
            self.sm_maps = torch.stack([self._sm_label_map() for _ in range(self.cfg.sm_num_maps)])
            self.n_labels = self.cfg.sm_num_labels + 1   # shapes 1..J; 0 only where a warp pads
        elif self.label_maps is None:
            self.n_labels = self.cfg.n_labels
        self._grid = identity_grid(self.shape, self.device)

    # ------------------------------------------------------------------ public
    @torch.no_grad()
    def sample(self, batch: int = 1) -> dict:
        if self.label_maps is not None:
            base_fix, base_mov = self._label_map_pair(batch)
        else:
            base_fix = base_mov = self._base_labels(batch)   # one map for both images (same_subj=True)
        disp = self._sm_pair_disp if self.cfg.pair_warp == "synthmorph" else self._random_disp
        lab_fix = warp(base_fix, disp(batch), mode="nearest")
        lab_mov = warp(base_mov, disp(batch), mode="nearest")
        fixed = self._fixed_image_sm(lab_fix) if self.cfg.fixed_model == "synthmorph" else self._fixed_image(lab_fix)
        moving, lab_mov, lesion, fov = self._moving_images(lab_mov, return_fov=True)
        return {"moving": moving, "fixed": fixed, "moving_labels": lab_mov,
                "fixed_labels": lab_fix, "lesion": lesion, "fov": fov}

    # ----------------------------------------------------------------- labels
    def _base_labels(self, B: int) -> torch.Tensor:
        dev, S = self.device, self.shape
        if self.label_maps is not None:
            idx = torch.randint(0, len(self.label_maps), (B,))
            lab = self.label_maps[idx].to(dev).long().unsqueeze(1)
            flip = torch.rand(B, device=dev) < self.cfg.flip_prob
            lab = torch.where(flip.view(-1, 1, 1, 1, 1), lab.flip(2), lab)
            return lab
        if self.sm_maps is not None:
            idx = torch.randint(0, len(self.sm_maps), (B,))
            lab = self.sm_maps[idx].to(dev).long().unsqueeze(1)
            if self.cfg.sm_flip:   # voxelmorph generators.synthmorph: flip a random subset of the axes
                out = []
                for b in range(B):
                    axes = (torch.randperm(3)[:int(torch.randint(0, 4, (1,)))] + 2).tolist()
                    out.append(lab[b:b + 1].flip(axes) if axes else lab[b:b + 1])
                lab = torch.cat(out)
            return lab
        K = self.n_labels
        noise = smooth_noise(B, K - 1, S, self.cfg.label_res, device=dev)
        noise = warp(noise, self._random_disp(B, std=2 * self.cfg.def_std))
        lab = noise.argmax(1, keepdim=True) + 1
        # ellipsoidal "brain" foreground with a perturbed boundary; outside = background (0)
        c = torch.tensor([(s - 1) / 2 for s in S], device=dev).view(1, 3, 1, 1, 1)
        half = torch.tensor([s / 2 for s in S], device=dev).view(1, 3, 1, 1, 1)
        radii = _u(0.7, 0.92, (B, 3, 1, 1, 1), dev) * half
        r = (((self._grid.unsqueeze(0) - c) / radii) ** 2).sum(1, keepdim=True)
        r = r + 0.3 * smooth_noise(B, 1, S, 16, device=dev)
        return torch.where(r < 1, lab, torch.zeros_like(lab))

    def _label_map_pair(self, B: int):
        """Fixed / moving segmentation maps: the same map (pair_subjects="same") or two different maps
        (SynthMorph sm-brains), flipped identically."""
        dev, n = self.device, len(self.label_maps)
        i = torch.randint(0, n, (B,))
        j = (i + torch.randint(1, n, (B,))) % n if (self.cfg.pair_subjects == "different" and n > 1) else i
        a = self.label_maps[i].to(dev).long().unsqueeze(1)
        b = self.label_maps[j].to(dev).long().unsqueeze(1)
        out_a, out_b = [], []
        for k in range(B):
            if self.cfg.label_flip == "axes":   # voxelmorph generators.synthmorph: random subset of the axes
                axes = (torch.randperm(3)[:int(torch.randint(0, 4, (1,)))] + 2).tolist()
            else:
                axes = [2] if torch.rand(1).item() < self.cfg.flip_prob else []
            out_a.append(a[k:k + 1].flip(axes) if axes else a[k:k + 1])
            out_b.append(b[k:k + 1].flip(axes) if axes else b[k:k + 1])
        return torch.cat(out_a), torch.cat(out_b)

    def _sm_label_map(self, max_tries: int = 20) -> torch.Tensor:
        """SynthMorph sm-shapes label map (authors' demo; synthmorph-torch generate_map): J noise images
        (draw_perlin, scales sm_noise_scales, std sm_noise_std), each warped by its own displacement field
        (scales sm_warp_scales, std sm_warp_std voxels), then argmax. Redrawn until all J labels occur
        (SMShapesDataset). Labels are 1..J (lireg keeps 0 for 'outside')."""
        cfg, dev, S, J = self.cfg, self.device, self.shape, self.cfg.sm_num_labels
        for _ in range(max_tries):
            chans = [warp(_perlin(1, 1, S, cfg.sm_noise_scales, cfg.sm_noise_std, dev),
                          _perlin(1, 3, S, cfg.sm_warp_scales, cfg.sm_warp_std, dev), padding_mode="border")
                     for _ in range(J)]
            lab = torch.cat(chans, 1).argmax(1)[0] + 1
            if lab.unique().numel() == J:
                break
        return lab.to(torch.uint8)

    def _random_disp(self, B: int, std: float | None = None) -> torch.Tensor:
        std = self.cfg.def_std if std is None else std
        s = _u(0.0, std, (B,), self.device)
        svf = smooth_noise(B, 3, self.shape, self.cfg.def_res, std=s, device=self.device)
        return integrate_svf(svf, 7)

    def _sm_pair_disp(self, B: int) -> torch.Tensor:
        """labels_to_image warp: SVF drawn at half resolution (scales res / 2, std sm_pair_warp_std),
        integrated in 5 steps, doubled and resized to full resolution."""
        cfg = self.cfg
        half = [s // 2 for s in self.shape]
        svf = _perlin(B, 3, half, [r / 2 for r in cfg.sm_pair_warp_res], cfg.sm_pair_warp_std, self.device)
        d = integrate_svf(svf, 5) * 2.0
        return F.interpolate(d, size=self.shape, mode="trilinear", align_corners=True)

    def _fov_mask(self, B: int) -> torch.Tensor:
        """(B, 1, *S) 1 inside the simulated field of view, 0 in blanked slabs (partial coverage)."""
        cfg, dev = self.cfg, self.device
        fov = torch.ones(B, 1, *self.shape, device=dev)
        for b in range(B):
            if torch.rand(1).item() >= cfg.crop_prob:
                continue
            ax = cfg.crop_axes[int(torch.randint(0, len(cfg.crop_axes), (1,)))]
            n = self.shape[ax]
            cut = int(n * cfg.crop_max_frac * torch.rand(1).item())
            lo_frac = [0.0, 1.0, torch.rand(1).item()][int(torch.randint(0, 3, (1,)))]  # low end, high end, both
            lo = int(round(cut * lo_frac))
            hi = cut - lo
            idx = [slice(None)] * 3
            if lo:
                idx[ax] = slice(0, lo)
                fov[b, 0][tuple(idx)] = 0
            if hi:
                idx[ax] = slice(n - hi, n)
                fov[b, 0][tuple(idx)] = 0
        return fov

    # ------------------------------------------------------------ fixed image
    def _fixed_image(self, lab: torch.Tensor) -> torch.Tensor:
        cfg, dev, B, K = self.cfg, self.device, lab.shape[0], self.n_labels
        means = torch.rand(B, K, device=dev)
        means[:, 0] = 0.0  # skull-stripped template: background 0
        stds = torch.rand(B, K, device=dev) * cfg.fixed_noise_std
        stds[:, 0] = 0.0
        img = _gather(means, lab) + _gather(stds, lab) * torch.randn(lab.shape, device=dev)
        out = []
        for b in range(B):
            out.append(gaussian_blur(img[b:b + 1], float(torch.rand(1)) * cfg.fixed_blur_max))
        img = torch.cat(out).clamp_min(0)
        img = img * torch.exp(smooth_noise(B, 1, self.shape, cfg.bias_res,
                                           std=_u(0, cfg.bias_std, (B,), dev), device=dev))
        fg = (lab > 0).float()
        img = normalize(img, fg)
        gamma = torch.exp(cfg.fixed_gamma_std * torch.randn(B, 1, 1, 1, 1, device=dev))
        return img.clamp_min(0) ** gamma * fg

    def _fixed_image_sm(self, lab: torch.Tensor) -> torch.Tensor:
        """neurite labels_to_image intensity model with its defaults: per-label mean U(25, 225) and std
        U(5, 25) (first label U(0, 225), U(0, 25)), first label zeroed with probability 0.2, Gaussian
        blur with sigma ~ U(0, 1) per axis, bias exp(perlin(scale 40, std 0.3)), clip to [0, 255],
        min-max normalisation, gamma exp(N(0, 0.25)). Label 0 (outside the warped map) stays 0."""
        cfg, dev, B, K = self.cfg, self.device, lab.shape[0], self.n_labels
        lo_m, lo_s = torch.full((K,), 25.0), torch.full((K,), 5.0)
        lo_m[1], lo_s[1] = 0.0, 0.0
        means = (lo_m + (225.0 - lo_m) * torch.rand(B, K)).to(dev)
        stds = (lo_s + (25.0 - lo_s) * torch.rand(B, K)).to(dev)
        means[:, 0], stds[:, 0] = 0.0, 0.0
        img = _gather(means, lab) + _gather(stds, lab) * torch.randn(lab.shape, device=dev)
        zero = torch.rand(B, 1, 1, 1, 1, device=dev) < cfg.sm_zero_background
        img = img * (1.0 - ((lab == 1) & zero).to(img.dtype))
        img = torch.cat([gaussian_blur(img[b:b + 1], [float(torch.rand(1)) * cfg.sm_blur_std for _ in range(3)])
                         for b in range(B)])
        img = img * torch.exp(_perlin(B, 1, self.shape, (cfg.sm_bias_res,), cfg.sm_bias_std, dev))
        img = img.clamp(0.0, 255.0)
        mn = img.amin(dim=(1, 2, 3, 4), keepdim=True)
        mx = img.amax(dim=(1, 2, 3, 4), keepdim=True)
        img = torch.where(mx > mn, (img - mn) / (mx - mn).clamp_min(1e-8), torch.zeros_like(img))
        return img ** torch.exp(cfg.sm_gamma_std * torch.randn(B, 1, 1, 1, 1, device=dev))

    # ----------------------------------------------------------- moving image
    def _lesions(self, fg: torch.Tensor) -> torch.Tensor:
        cfg, dev, B = self.cfg, self.device, fg.shape[0]
        les = torch.zeros_like(fg)
        for b in range(B):
            if torch.rand(1).item() > cfg.lesion_prob:
                continue
            flat = fg[b, 0].flatten()
            if flat.sum() == 0:
                continue
            for _ in range(int(torch.randint(1, cfg.max_lesions + 1, (1,)))):
                ci = torch.multinomial(flat, 1)
                center = torch.stack(torch.unravel_index(ci, self.shape)).float().view(3, 1, 1, 1)
                radii = _u(cfg.lesion_radius[0], cfg.lesion_radius[1], (3, 1, 1, 1), dev)
                d = (((self._grid - center) / radii) ** 2).sum(0, keepdim=True)
                d = d + 0.5 * smooth_noise(1, 1, self.shape, 4, device=dev)[0]
                les[b] = torch.maximum(les[b], (d < 1).float())
        return les * fg

    force_lesion_type: str | None = None  # set by evaluation code to render one lesion type

    def _lesion_factors(self, B: int):
        """Per-sample (ADC factor, S0 factor), each (B, 1, 1, 1, 1), following cfg.lesion_mix.

        Always consumes the same random numbers, so a pair rendered with and without a lesion
        (same seed) differs only by the lesion.
        """
        cfg, dev = self.cfg, self.device
        names = [n for n, _ in cfg.lesion_mix]
        probs = torch.tensor([float(p) for _, p in cfg.lesion_mix])
        pick = torch.multinomial(probs / probs.sum(), B, replacement=True)
        u_a, u_s = torch.rand(B, device=dev), torch.rand(B, device=dev)
        fa, fs = torch.empty(B, device=dev), torch.empty(B, device=dev)
        ranges = {"acute": (cfg.lesion_adc_factor, cfg.lesion_s0_factor),
                  "subacute": (cfg.subacute_adc_factor, cfg.subacute_s0_factor),
                  "chronic": (cfg.chronic_adc_factor, cfg.chronic_s0_factor),
                  "random": (cfg.random_adc_factor, cfg.random_s0_factor)}
        for b in range(B):
            t = self.force_lesion_type or names[int(pick[b])]
            (a0, a1), (s0_, s1) = ranges[t]
            if t == "random":
                fa[b] = math.exp(math.log(a0) + (math.log(a1) - math.log(a0)) * u_a[b].item())
            else:
                fa[b] = a0 + (a1 - a0) * u_a[b]
            fs[b] = s0_ + (s1 - s0_) * u_s[b]
        return fa.view(B, 1, 1, 1, 1), fs.view(B, 1, 1, 1, 1)

    def _epi_distortion(self, B: int):
        cfg, dev = self.cfg, self.device
        field = smooth_noise(B, 1, self.shape, cfg.epi_res, device=dev)
        field = field / field.abs().amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
        shift = _u(-cfg.epi_max_shift, cfg.epi_max_shift, (B, 1, 1, 1, 1), dev)
        shift = shift * (torch.rand(B, 1, 1, 1, 1, device=dev) < cfg.epi_prob)
        field = field * shift
        disp = torch.zeros(B, 3, *self.shape, device=dev)
        jac = torch.ones(B, 1, *self.shape, device=dev)
        for b in range(B):
            pe = cfg.pe_axes[int(torch.randint(0, len(cfg.pe_axes), (1,)))]
            disp[b, pe] = field[b, 0]
            jac[b, 0] = (1.0 + torch.gradient(field[b, 0], dim=pe)[0]).clamp_min(0)
        return disp, jac

    def _slice_psf(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        ax = cfg.slice_axis
        out = []
        for b in range(x.shape[0]):
            xb = x[b:b + 1]
            if torch.rand(1).item() < cfg.psf_prob:
                thick = float(_u(cfg.slice_mm[0], cfg.slice_mm[1], (1,), "cpu")) / cfg.voxel_mm
                sig = [0.0, 0.0, 0.0]
                sig[ax] = thick / 2.355  # FWHM = slice thickness
                xb = gaussian_blur(xb, sig)
                low = list(self.shape)
                low[ax] = max(2, int(round(self.shape[ax] / thick)))
                xb = F.interpolate(xb, size=low, mode="trilinear", align_corners=True)
                xb = F.interpolate(xb, size=self.shape, mode="trilinear", align_corners=True)
            out.append(xb)
        return torch.cat(out)

    def _moving_images(self, lab: torch.Tensor, return_fov: bool = False):
        cfg, dev, B, K = self.cfg, self.device, lab.shape[0], self.n_labels
        S = self.shape
        s0_l = _u(*cfg.s0_range, (B, K), dev)
        adc_l = _u(*cfg.adc_range, (B, K), dev)
        s0_l[:, 0] = 0.0
        adc_l[:, 0] = 0.0
        s0 = _gather(s0_l, lab) * (1 + cfg.texture_std * smooth_noise(B, 1, S, 4, device=dev))
        adc = _gather(adc_l, lab) * (1 + cfg.texture_std * smooth_noise(B, 1, S, 4, device=dev))
        s0, adc = s0.clamp_min(0), adc.clamp(0, cfg.adc_max)
        fg = (lab > 0).float()

        # lesion: joint DWI-up / ADC-down at the same location
        lesion = self._lesions(fg)
        fa, fs = self._lesion_factors(B)
        adc = (adc * (1 - lesion * (1 - fa))).clamp(0, cfg.adc_max)
        s0 = s0 * (1 + lesion * (fs - 1))
        dwi = s0 * torch.exp(-cfg.b_value * adc)

        # EPI distortion: geometry (labels, lesion, mask move too) + Jacobian intensity modulation
        disp, jac = self._epi_distortion(B)
        s0 = warp(s0, disp) * jac
        dwi = warp(dwi, disp) * jac
        lab = warp(lab, disp, mode="nearest")
        lesion = warp(lesion, disp, mode="nearest")
        fg = (lab > 0).float()

        # anisotropic slice PSF, shared bias field, independent Rician noise
        s0, dwi = self._slice_psf(torch.cat([s0, dwi], 1)).split(1, 1)
        bias_on = (torch.rand(B, device=dev) < cfg.bias_prob).float()
        bias = torch.exp(smooth_noise(B, 1, S, cfg.bias_res,
                                      std=_u(0, cfg.bias_std, (B,), dev) * bias_on, device=dev))
        sigma = _u(*cfg.noise_std, (B,), dev)
        s0 = _rician(s0.clamp_min(0) * bias, sigma)
        dwi = _rician(dwi.clamp_min(0) * bias, sigma)

        # partial coverage: blanked slabs carry no signal and no labels; the loss ignores them (fov)
        fov = self._fov_mask(B)
        sig = fg * fov
        lab = lab * fov.long()
        lesion = lesion * fov

        # measured ADC as a scanner would compute it, then the inference-time physics module
        eps = 1e-6
        adc_m = (torch.log(s0.clamp_min(eps) / dwi.clamp_min(eps)) / cfg.b_value)
        adc_m = adc_m.clamp(0, cfg.adc_max) * sig
        dwi_m = dwi * sig
        b0_syn = synth_b0(dwi_m, adc_m, cfg.b_value, cfg.adc_max)
        moving = normalize(torch.cat([b0_syn, dwi_m, adc_m], 1), sig, mode=cfg.norm_mode)
        return (moving, lab, lesion, fov) if return_fov else (moving, lab, lesion)


def _center_crop_pad(arr: np.ndarray, shape) -> np.ndarray:
    out = np.zeros(shape, dtype=arr.dtype)
    src, dst = [], []
    for a, s in zip(arr.shape, shape):
        if a >= s:
            o = (a - s) // 2
            src.append(slice(o, o + s)); dst.append(slice(0, s))
        else:
            o = (s - a) // 2
            src.append(slice(0, a)); dst.append(slice(o, o + a))
    out[tuple(dst)] = arr[tuple(src)]
    return out
