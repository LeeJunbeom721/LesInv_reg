"""Module 1: physics module (no learnable parameters).

* synthetic b0 from the mono-exponential model  S_b = S_0 exp(-b ADC)  ->  S_0 = S_b exp(b ADC)
* lesion weight map  w(x) = 1 - sigma(z_DWI) * sigma(-z_ADC)
  -> voxels with the restricted-diffusion signature (DWI high AND ADC low) are softly down-weighted.
"""
from __future__ import annotations

import math

import torch

ADC_MAX = 3.5e-3  # mm^2/s (free water at body temperature ~3.0e-3)


def synth_b0(dwi: torch.Tensor, adc: torch.Tensor, b: float = 1000.0,
             adc_max: float = ADC_MAX) -> torch.Tensor:
    """b0 = DWI * exp(b * clip(ADC, 0, adc_max)). ADC must be in mm^2/s."""
    adc = adc.clamp(0.0, adc_max)
    return dwi.clamp_min(0.0) * torch.exp(b * adc)


def zscore(x: torch.Tensor, mask: torch.Tensor | None = None, robust: bool = False,
           eps: float = 1e-8) -> torch.Tensor:
    """z-score of a single volume (any shape) using statistics inside ``mask``.

    robust=True uses median / (1.4826 * MAD), which is less influenced by large lesions.
    """
    vals = x[mask > 0] if mask is not None else x.flatten()
    if vals.numel() == 0:
        return torch.zeros_like(x)
    if vals.numel() > 2_000_000:  # torch.quantile/median size limits & speed
        vals = vals[torch.randint(0, vals.numel(), (2_000_000,), device=vals.device)]
    if robust:
        center = vals.median()
        scale = 1.4826 * (vals - center).abs().median()
    else:
        center, scale = vals.mean(), vals.std()
    return (x - center) / (scale + eps)


def lesion_weight(dwi: torch.Tensor, adc: torch.Tensor, mask: torch.Tensor | None = None,
                  slope: float = 1.0, offset: float = 0.0, robust: bool = False) -> torch.Tensor:
    """w(x) = 1 - sigma(k (z_DWI - t)) * sigma(k (-z_ADC - t)); defaults k=1, t=0 match the spec.

    Outside ``mask`` w = 1. Values lie in (0, 1); a voxel with clear DWI hyperintensity and ADC
    hypointensity gets w -> 0.
    """
    z_d = zscore(dwi, mask, robust)
    z_a = zscore(adc, mask, robust)
    w = 1.0 - torch.sigmoid(slope * (z_d - offset)) * torch.sigmoid(slope * (-z_a - offset))
    if mask is not None:
        w = torch.where(mask > 0, w, torch.ones_like(w))
    return w


ADC_SCALE_CANDIDATES = (1.0, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
ADC_PARENCHYMA_MEDIAN = 0.80e-3     # typical median brain-parenchyma ADC (mm^2/s), scanner-independent
ADC_PLAUSIBLE_MEDIAN = (0.4e-3, 2.0e-3)


def detect_adc_scale(adc, mask=None) -> tuple[float, float, bool]:
    """Pick the factor that converts stored ADC values to mm^2/s from the tissue values themselves.

    Units differ by powers of ten between scanners / converters (mm^2/s, x1e-3, x1e-6, x1e-7, ...,
    or a scl_slope already applied), while the median parenchymal ADC sits around 0.7-1.0e-3 mm^2/s
    everywhere. So the candidate whose scaled median is closest (in log10) to 0.85e-3 is chosen;
    even a large lesion shifting the median cannot move it by a decade.

    Returns (scale, median after scaling in mm^2/s, ok). ``ok`` is False when the scaled median falls
    outside 0.4-2.0e-3 (ambiguous; override with an explicit --adc-scale).
    """
    adc = torch.as_tensor(adc)
    sel = (torch.as_tensor(mask) > 0) if mask is not None else (adc > 0)
    v = adc[sel]
    v = v[torch.isfinite(v) & (v > 0)].double()
    if v.numel() == 0:
        return 1.0, float("nan"), False
    med = v.median().item()
    scale = min(ADC_SCALE_CANDIDATES,
                key=lambda s: abs(math.log10(med * s / ADC_PARENCHYMA_MEDIAN)))
    est = med * scale
    return scale, est, ADC_PLAUSIBLE_MEDIAN[0] < est < ADC_PLAUSIBLE_MEDIAN[1]


def guess_adc_scale(adc, mask=None) -> float:
    """Backward-compatible wrapper around :func:`detect_adc_scale` (scale only)."""
    return detect_adc_scale(adc, mask)[0]


ADC_SNAP_DECADES = 0.35   # a power-of-ten unit is accepted when it puts parenchyma within this of the reference
ADC_CSF_RATIO_MIN = 1.5   # CSF / parenchyma ADC is ~3-4 in a real ADC map (< 1 for an exp(-b ADC) map)


def infer_adc_scale(adc, dwi, mask=None) -> dict:
    """ADC -> mm^2/s factor, using the DWI to find parenchyma and CSF (independent of the ADC unit).

    * parenchyma = voxels bright on the b=1000 DWI (> 0.3 x its 99th percentile), CSF = dark but above
      background (0.08-0.25 x). Their ADC ratio (~3-4) checks that the file is an ADC map at all.
    * If a power of ten (mm^2/s, x1e-3, x1e-6, ...) puts the parenchyma median within ``ADC_SNAP_DECADES``
      of 0.8e-3, that unit is used (method ``"unit"``).
    * Otherwise, when the CSF/parenchyma ratio confirms an ADC map, the file carries a non-standard factor
      (e.g. rescaled by a converter); the factor is fitted so parenchyma = 0.8e-3 (method ``"fitted"``).
    * Else the nearest unit is returned with ``ok=False`` (method ``"ambiguous"``).

    Returns dict(scale, method, ok, tissue_median_raw, csf_tissue_ratio).
    """
    import numpy as np

    a = np.asarray(adc, dtype=np.float64)
    d = np.asarray(dwi, dtype=np.float64)
    valid = np.isfinite(a) & (a > 0) & np.isfinite(d)
    if mask is not None:
        valid &= np.asarray(mask) > 0
    if valid.sum() < 1000:
        scale, _, ok = detect_adc_scale(torch.from_numpy(a), None if mask is None else torch.as_tensor(mask))
        return dict(scale=scale, method="unit" if ok else "ambiguous", ok=ok,
                    tissue_median_raw=float("nan"), csf_tissue_ratio=float("nan"))
    hi = np.percentile(d[valid], 99)
    tissue = valid & (d > 0.3 * hi)
    csf = valid & (d > 0.08 * hi) & (d < 0.25 * hi)
    med_t = float(np.median(a[tissue])) if tissue.sum() else float(np.median(a[valid]))
    ratio = float(np.median(a[csf]) / med_t) if csf.sum() >= 100 else float("nan")
    unit = min(ADC_SCALE_CANDIDATES, key=lambda s: abs(math.log10(med_t * s / ADC_PARENCHYMA_MEDIAN)))
    if abs(math.log10(med_t * unit / ADC_PARENCHYMA_MEDIAN)) <= ADC_SNAP_DECADES:
        scale, method, ok = unit, "unit", True
    elif ratio >= ADC_CSF_RATIO_MIN:
        scale, method, ok = float(f"{ADC_PARENCHYMA_MEDIAN / med_t:.2g}"), "fitted", True
    else:
        scale, method, ok = unit, "ambiguous", False
    return dict(scale=scale, method=method, ok=ok, tissue_median_raw=med_t,
                csf_tissue_ratio=round(ratio, 2) if math.isfinite(ratio) else ratio)
