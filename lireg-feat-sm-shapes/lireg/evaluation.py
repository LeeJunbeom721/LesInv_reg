"""Ground-truth-free evaluation of DWI/ADC -> template registrations (any method).

Every method is expressed as a pull-back voxel displacement on the template grid, applied to the
*affine-aligned* subject volumes (the affine is shared, so only the nonlinear part is compared).
Metrics:

* anatomy   : central-CSF (ventricle) Dice / surface distance inside one template-space region, with the
              template CSF volume-matched to the warped subject CSF (ADC > 1.9e-3); brain-outline Dice / HD95
* lesion    : lesion volume ratio (after / before the nonlinear warp), |log J| inside the lesion
              vs a peri-lesional ring, the mirrored contralateral region and the whole brain
* regularity: folding %, Jacobian 1st / 99th percentile, std of log J in the brain
* cohort    : pairwise NCC between subjects' warped b0 (lesions excluded), see ``pairwise_ncc``
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from .transforms import jacobian_determinant, warp

CSF_ADC = 1.9e-3  # mm^2/s; midpoint of parenchyma (~0.8e-3) and CSF (~3.0e-3)


# ----------------------------------------------------------------------------- masks
def _components(m: np.ndarray, min_vox: int) -> np.ndarray:
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_vox
    return keep[lab]


def central_box(brain: np.ndarray, frac=(0.2, 0.3, 0.25)) -> np.ndarray:
    """Box around the brain centre (axes x, y, z), half-widths = frac x brain extent."""
    idx = np.argwhere(brain)
    lo, hi = idx.min(0), idx.max(0)
    c, half = (lo + hi) / 2.0, (hi - lo) * np.asarray(frac)
    box = np.zeros(brain.shape, bool)
    sl = tuple(slice(int(max(c[i] - half[i], 0)), int(c[i] + half[i]) + 1) for i in range(3))
    box[sl] = True
    return box


def csf_roi(tmask: np.ndarray, zooms, depth_mm: float = 12.0) -> np.ndarray:
    """Template-space region of the ventricles: central box AND deeper than ``depth_mm`` from the
    brain surface (excludes sulcal / Sylvian / basal-cistern CSF). One region for every method."""
    deep = ndimage.distance_transform_edt(tmask, sampling=zooms) > depth_mm
    return central_box(tmask) & deep


def subject_csf(adc_mm2s: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """CSF-dominated voxels (ADC above the parenchyma/CSF midpoint)."""
    return brain & (adc_mm2s > CSF_ADC)


def matched_template_csf(t1: np.ndarray, roi: np.ndarray, n_vox: int) -> np.ndarray:
    """The ``n_vox`` darkest template voxels inside ``roi`` (T1: CSF dark). Volume-matched to the
    warped subject CSF, so no template-specific intensity threshold is needed."""
    out = np.zeros(t1.shape, bool)
    if n_vox <= 0:
        return out
    idx = np.flatnonzero(roi)
    order = np.argsort(t1.ravel()[idx], kind="stable")[:n_vox]
    out.ravel()[idx[order]] = True
    return out


def auto_lesion_mask(dwi: np.ndarray, adc_mm2s: np.ndarray, brain: np.ndarray, zooms,
                     z_thr: float = 3.0, min_ml: float = 0.2) -> np.ndarray:
    """DWI-hyperintense, non-CSF voxels (robust z > z_thr inside the brain), small specks removed.

    DWI-based on purpose: at ~1 week the ADC pseudo-normalises while DWI stays bright.
    Evaluation only - pass a manual mask when one exists.
    """
    v = dwi[brain]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-8
    cand = brain & ((dwi - med) / mad > z_thr) & (adc_mm2s < CSF_ADC)
    cand = ndimage.binary_opening(cand)
    return _components(cand, int(np.ceil(min_ml * 1000.0 / float(np.prod(zooms)))))


def mirror_lr(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Mirror across world x = 0 (template midline); axis-aligned template grids."""
    sx, ox = affine[0, 0], affine[0, 3]
    if abs(sx) < 1e-6 or not np.allclose(affine[0, 1:3], 0):
        return mask[::-1]
    i = np.arange(mask.shape[0])
    j = np.rint(-2.0 * ox / sx - i).astype(int)
    ok = (j >= 0) & (j < mask.shape[0])
    out = np.zeros_like(mask)
    out[i[ok]] = mask[j[ok]]
    return out


# ----------------------------------------------------------------------------- overlap / distance
def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / s) if s else float("nan")


def surface_distance(a: np.ndarray, b: np.ndarray, zooms) -> tuple[float, float]:
    """(mean symmetric surface distance, HD95) in mm."""
    if not a.any() or not b.any():
        return float("nan"), float("nan")
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=zooms)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=zooms)[sb]
    d = np.concatenate([da, db])
    return float(d.mean()), float(np.percentile(d, 95))


# ----------------------------------------------------------------------------- warping
def warp_np(vol: np.ndarray, disp: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Pull-warp a template-grid volume with a (3, X, Y, Z) voxel displacement."""
    src = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None]
    d = torch.from_numpy(np.ascontiguousarray(disp, dtype=np.float32))[None]
    out = warp(src, d)[0, 0].numpy()
    return out > 0.5 if nearest else out


def jacobian_np(disp: np.ndarray) -> np.ndarray:
    d = torch.from_numpy(np.ascontiguousarray(disp, dtype=np.float32))[None]
    return jacobian_determinant(d)[0, 0].numpy()


def ants_warp_to_disp(warp_field: np.ndarray, zooms) -> np.ndarray:
    """ANTs displacement (X, Y, Z, 3) in mm, on an identity-direction grid with spacing ``zooms``
    -> (3, X, Y, Z) voxel displacement."""
    return np.moveaxis(warp_field, -1, 0) / np.asarray(zooms, dtype=np.float32).reshape(3, 1, 1, 1)


# ----------------------------------------------------------------------------- per-method metrics
def evaluate_displacement(disp: np.ndarray, subj: dict, tmpl: dict) -> tuple[dict, dict]:
    """Metrics for one method.

    subj: affine-aligned subject masks on the template grid - ``brain`` (native brain mask),
          ``csf`` (:func:`subject_csf`), ``lesion`` (may be empty).
    tmpl: ``brain`` (template brain mask), ``t1`` (template intensities, CSF dark), ``roi``
          (:func:`csf_roi`), ``affine``, ``zooms``.
    Returns (metrics, warped masks).
    """
    z = tmpl["zooms"]
    w = {k: warp_np(subj[k].astype(np.float32), disp, nearest=True) for k in ("brain", "csf", "lesion")}
    w["csf"] &= tmpl["roi"]
    w["template_csf"] = matched_template_csf(tmpl["t1"], tmpl["roi"], int(w["csf"].sum()))
    jac = jacobian_np(disp)
    tb = tmpl["brain"]
    logj = np.log(np.clip(jac, 1e-3, None))
    alj = np.abs(logj)
    m = {}
    m["vent_dice"] = dice(w["csf"], w["template_csf"])
    m["vent_msd_mm"], m["vent_hd95_mm"] = surface_distance(w["csf"], w["template_csf"], z)
    m["brain_dice"] = dice(w["brain"], tb)
    _, m["brain_hd95_mm"] = surface_distance(w["brain"], tb, z)
    m["fold_pct"] = float(100.0 * (jac[tb] <= 0).mean())
    m["jac_p1"], m["jac_p99"] = (float(x) for x in np.percentile(jac[tb], [1, 99]))
    m["logj_std"] = float(logj[tb].std())
    m["brain_abslogj"] = float(alj[tb].mean())
    les = w["lesion"]
    nb = subj["lesion"].sum()
    if nb > 0 and les.any():
        it = max(int(round(5.0 / float(min(z)))), 1)
        ring = ndimage.binary_dilation(les, iterations=it) & ~les & tb
        mir = mirror_lr(les, tmpl["affine"]) & ~les & tb
        m["lesion_ml"] = float(nb * np.prod(z) / 1000.0)
        m["lesion_vol_ratio"] = float(les.sum() / nb)
        m["lesion_abslogj"] = float(alj[les].mean())
        m["ring_abslogj"] = float(alj[ring].mean()) if ring.any() else float("nan")
        m["mirror_abslogj"] = float(alj[mir].mean()) if mir.any() else float("nan")
        m["lesion_index"] = m["lesion_abslogj"] / max(m["brain_abslogj"], 1e-6)
    else:
        for k in ("lesion_ml", "lesion_vol_ratio", "lesion_abslogj", "ring_abslogj", "mirror_abslogj",
                  "lesion_index"):
            m[k] = float("nan")
        if nb > 0:
            m["lesion_ml"] = float(nb * np.prod(z) / 1000.0)
            m["lesion_vol_ratio"] = 0.0
    return m, w


# ----------------------------------------------------------------------------- cohort
def pairwise_ncc(images: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    """Per-subject mean NCC with every other subject (inside each pair's common mask)."""
    n = len(images)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    s = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            mk = masks[i] & masks[j]
            if mk.sum() < 100:
                s[i, j] = s[j, i] = np.nan
                continue
            a, b = images[i][mk].astype(np.float64), images[j][mk].astype(np.float64)
            a, b = a - a.mean(), b - b.mean()
            s[i, j] = s[j, i] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
    for i in range(n):
        out[i] = np.nanmean(np.delete(s[i], i))
    return out
