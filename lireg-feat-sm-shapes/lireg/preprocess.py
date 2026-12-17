"""Inference-time preprocessing:

DWI/ADC -> (physics) b0_syn + w(x) -> skull strip -> affine to template (MNI) grid.

Skull stripping: a given brain mask, ``mri_synthstrip`` (FreeSurfer) if available, or a simple
Otsu-based fallback. Affine registration uses ANTsPy (``pip install antspyx``); if the data are
already on the template grid pass ``affine=False``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import torch
from scipy import ndimage

from .physics import ADC_PLAUSIBLE_MEDIAN, infer_adc_scale, lesion_weight, synth_b0
from .utils import load_nifti


# --------------------------------------------------------------- skull strip
def _otsu(x: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = ((hist * centers).sum() - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return float(centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def threshold_brain_mask(b0: np.ndarray) -> np.ndarray:
    """Crude fallback brain mask (Otsu + morphology + largest component). Prefer SynthStrip."""
    img = ndimage.gaussian_filter(b0.astype(np.float32), 1.0)
    pos = img[img > 0]
    if pos.size == 0:
        return np.zeros_like(b0, dtype=bool)
    m = img > _otsu(np.clip(pos, 0, np.percentile(pos, 99.5)))
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndimage.binary_closing(m, iterations=3)
    return ndimage.binary_fill_holes(m)


def synthstrip_mask(img_nib, tmpdir: str) -> np.ndarray:
    import nibabel as nib
    src, dst = os.path.join(tmpdir, "ss_in.nii.gz"), os.path.join(tmpdir, "ss_mask.nii.gz")
    nib.save(img_nib, src)
    subprocess.run(["mri_synthstrip", "-i", src, "-m", dst], check=True, capture_output=True)
    return np.asarray(nib.load(dst).dataobj) > 0


# --------------------------------------------------------------- affine
def affine_to_template(volumes: dict, interps: dict, ref_img, template_path: str, ref_key: str,
                       tmpdir: str, mask_key: str | None = "brainmask"):
    """Affinely register ``volumes[ref_key]`` (masked) to the template and resample all volumes.

    volumes: name -> numpy array on the native grid of ``ref_img``.
    Returns (dict name -> numpy on template grid, list of transform files).
    """
    try:
        import ants
    except ImportError as e:  # pragma: no cover
        raise ImportError("Affine registration needs ANTsPy: pip install antspyx "
                          "(or pass --no-affine for data already on the template grid)") from e
    import nibabel as nib

    def to_ants(arr, name):
        p = os.path.join(tmpdir, f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(arr.astype(np.float32), ref_img.affine), p)
        return ants.image_read(p)

    fixed = ants.image_read(template_path)
    ref = volumes[ref_key] * (volumes[mask_key] > 0) if mask_key in volumes else volumes[ref_key]
    reg = ants.registration(fixed=fixed, moving=to_ants(ref, "ref"), type_of_transform="Affine",
                            outprefix=os.path.join(tmpdir, "aff_"))
    out = {}
    for name, arr in volumes.items():
        warped = ants.apply_transforms(fixed=fixed, moving=to_ants(arr, name),
                                       transformlist=reg["fwdtransforms"],
                                       interpolator=interps.get(name, "linear"))
        out[name] = warped.numpy().astype(np.float32)
    return out, reg["fwdtransforms"]


# --------------------------------------------------------------- template mask
def template_brain_mask(template: np.ndarray, mask_path: str | None = None) -> np.ndarray:
    """Brain mask on the template grid: the given template mask (e.g. MNI152_T1_1mm_brain_mask) or, if none,
    the non-zero voxels of the skull-stripped template. Holes are filled in 3D and slice by slice: the MNI152
    brain mask excludes some interior CSF (e.g. a spot behind the midbrain) that connects to the outside in 3D,
    so 3D filling alone would leave it."""
    m = (load_nifti(mask_path)[0] > 0) if mask_path else (template > 0)
    return _fill_slices(m)


def _fill_slices(m: np.ndarray) -> np.ndarray:
    """Fill holes in 3D, then slice by slice along each axis (gaps closed in a slice but open in 3D)."""
    m = ndimage.binary_fill_holes(m)
    for ax in range(3):
        m = np.stack([ndimage.binary_fill_holes(np.take(m, i, axis=ax)) for i in range(m.shape[ax])], axis=ax)
    return m


def fill_subject_mask(subject: np.ndarray, template_mask: np.ndarray, core_vox: int,
                      band_vox: int = 0) -> tuple[np.ndarray, dict]:
    """Fill holes in the subject brain mask while keeping its outer boundary, and trim gross non-brain.

    core = template brain mask eroded by ``core_vox`` voxels ("certainly brain" after the affine alignment).
    mask = subject | core, then hole filling (3D and per slice). Gaps that open to the outside (e.g. a frontal
    midline or sulcal gap left by intensity thresholding) are closed in their deep part by the core, while the
    outer boundary stays the subject's own, so an atrophic brain is not inflated to the template shape.
    band_vox > 0: voxels farther than ``band_vox`` outside the template brain (e.g. orbits, sinuses, EPI
    pile-up at the skull base that intensity thresholding took as brain) are removed and only the largest
    connected component is kept; inside that band the subject boundary is untouched.
    Returns the mask and QC numbers (``core_outside_subject_pct`` > a few % suggests a poor affine).
    """
    subject = subject > 0
    core = ndimage.binary_erosion(template_mask > 0, iterations=int(core_vox)) if core_vox > 0 else np.zeros_like(subject)
    m = _fill_slices(subject | core)
    trimmed = 0
    if band_vox > 0:
        band = ndimage.binary_dilation(template_mask > 0, iterations=int(band_vox))
        trimmed = int((m & ~band).sum())
        m = m & band
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            keep = lab == (int(np.argmax(sizes)) + 1)
            trimmed += int((m & ~keep).sum())
            m = keep
        m = _fill_slices(m)
    # QC: core voxels beyond the subject's *outer* boundary (gaps/holes up to ~4 x core width are closed first,
    # so filling them does not count) -> a large value means the affine or the subject mask is off
    k = 2 * max(core_vox, 1)
    hull = _fill_slices(ndimage.binary_closing(np.pad(subject, k), iterations=k))[k:-k, k:-k, k:-k]
    qc = {"mask_native_vox": int(subject.sum()), "mask_filled_added_vox": int((m & ~subject).sum()),
          "mask_trimmed_vox": trimmed,
          "core_outside_subject_pct": round(100.0 * float((core & ~hull).sum()) / max(int(core.sum()), 1), 2)}
    return m, qc


# --------------------------------------------------------------- pipeline
def prepare_subject(dwi_path: str, adc_path: str, template_path: str, lesion_path: str | None = None,
                    brain_mask_path: str | None = None, strip: str = "auto", adc_scale="auto",
                    affine: bool = True, b_value: float = 1000.0, w_slope: float = 1.0,
                    w_offset: float = 0.0, w_robust: bool = False, keep_transform_dir: str | None = None,
                    mask_mode: str = "native", template_mask_path: str | None = None,
                    core_erode_mm: float = 5.0, band_mm: float = 6.0) -> dict:
    """Run the full preprocessing; returns numpy volumes on the template grid + metadata.

    mask_mode "native": the subject's own skull-strip mask is applied in native space and carried to the
                       template grid (holes in that mask stay holes in every output).
    mask_mode "fill"  : the subject mask keeps its outer boundary but its holes are filled on the template grid
                       (after the affine) with the template brain mask eroded by ``core_erode_mm`` (see
                       fill_subject_mask); voxels more than ``band_mm`` outside the template brain (orbits,
                       sinuses, skull-base EPI pile-up) are trimmed. The data are masked there, so signal inside
                       the former holes is kept.
    """
    if mask_mode not in ("native", "fill"):
        raise ValueError(f"mask_mode must be 'native' or 'fill', got {mask_mode!r}")
    dwi, dwi_img = load_nifti(dwi_path)
    adc, _ = load_nifti(adc_path)
    if dwi.ndim == 4:  # e.g. trace-weighted stored with a singleton/extra volume axis
        dwi = dwi[..., -1]
    tmpl, tmpl_img = load_nifti(template_path)

    adc_raw = adc
    given_mask = load_nifti(brain_mask_path)[0] > 0 if brain_mask_path else None
    auto = str(adc_scale).lower() == "auto"
    adc_info = {"adc_scale_source": "auto" if auto else "manual"}
    if auto:
        # first pass: given mask, else all positive voxels (the brain mask needs b0, which needs ADC);
        # the DWI marks parenchyma / CSF, so non-power-of-ten factors are recognised too
        sc = infer_adc_scale(adc_raw, dwi, given_mask)
        scale = sc["scale"]
    else:
        scale = float(adc_scale)
    adc = adc_raw * scale  # -> mm^2/s
    b0 = synth_b0(torch.from_numpy(dwi), torch.from_numpy(adc), b_value).numpy()

    with tempfile.TemporaryDirectory() as tmp:
        # skull strip (native space)
        if given_mask is not None:
            mask = given_mask
        elif strip == "none":
            mask = (dwi > 0) | (adc > 0)
        elif strip == "synthstrip" or (strip == "auto" and shutil.which("mri_synthstrip")):
            import nibabel as nib
            mask = synthstrip_mask(nib.Nifti1Image(b0.astype(np.float32), dwi_img.affine), tmp)
        else:
            mask = threshold_brain_mask(b0)
        mask_t = torch.from_numpy(mask.astype(np.float32))

        # verify the ADC unit inside the brain mask (background zeros / noise excluded)
        if auto:
            m_sc = infer_adc_scale(adc_raw, dwi, mask)
            if abs(np.log10(m_sc["scale"] / scale)) > 0.05:
                warnings.warn(f"{adc_path}: ADC scale changed from {scale:g} (all voxels) to {m_sc['scale']:g} "
                              "(brain mask); recomputing b0 with the masked estimate")
                scale = m_sc["scale"]
                adc = adc_raw * scale
                b0 = synth_b0(torch.from_numpy(dwi), torch.from_numpy(adc), b_value).numpy()
            sc = m_sc
            adc_info.update(adc_scale_method=sc["method"], adc_csf_tissue_ratio=sc["csf_tissue_ratio"])
            if sc["method"] == "fitted":
                warnings.warn(f"{adc_path}: ADC stored with a non-standard factor (parenchyma {sc['tissue_median_raw']:.4g}, "
                              f"CSF/parenchyma {sc['csf_tissue_ratio']:.1f}); using fitted scale {scale:g} "
                              "(parenchyma -> 0.8e-3 mm^2/s). Override with --adc-scale")
            elif sc["method"] == "ambiguous":
                warnings.warn(f"{adc_path}: CSF/parenchyma ADC ratio {sc['csf_tissue_ratio']} (expected ~3); "
                              "this may not be an ADC map (< 1: exp(-b ADC) map?)")
        vals = adc_raw[mask & np.isfinite(adc_raw) & (adc_raw > 0)]
        median = float(np.median(vals)) * scale if vals.size else float("nan")
        ok = ADC_PLAUSIBLE_MEDIAN[0] < median < ADC_PLAUSIBLE_MEDIAN[1]
        adc_info.update(adc_scale=scale, adc_median_mm2s=median, adc_scale_ok=bool(ok))
        if not ok:
            warnings.warn(f"{adc_path}: ADC scale ambiguous - brain median {median:.3g} mm^2/s after "
                          f"scale {scale:g} (expected 0.4-2.0e-3); set --adc-scale explicitly")

        # lesion weight map (native space, physics module)
        w = lesion_weight(torch.from_numpy(dwi), torch.from_numpy(adc), mask_t,
                          w_slope, w_offset, w_robust).numpy()

        if mask_mode == "native":
            vols = {"dwi": dwi * mask, "adc": adc * mask, "b0": b0 * mask, "w": w,
                    "brainmask": mask.astype(np.float32)}
        else:  # fill: keep the signal inside the native mask's holes; masking happens on the template grid
            vols = {"dwi": dwi, "adc": adc, "b0": b0, "brainmask": mask.astype(np.float32)}
        interps = {"brainmask": "linear", "lesion": "linear"}  # thresholded at 0.5 below
        if lesion_path:
            vols["lesion"] = (load_nifti(lesion_path)[0] > 0).astype(np.float32)

        transforms = []
        if affine:
            vols, transforms = affine_to_template(vols, interps, dwi_img, template_path, "b0", tmp)
            if keep_transform_dir:
                os.makedirs(keep_transform_dir, exist_ok=True)
                kept = []
                for t in transforms:
                    dst = os.path.join(keep_transform_dir, "affine_" + os.path.basename(t).replace("aff_", ""))
                    shutil.copy(t, dst)
                    kept.append(dst)
                transforms = kept
        else:
            for k, v in vols.items():
                if v.shape != tmpl.shape:
                    raise ValueError(f"--no-affine: {k} has shape {v.shape}, template {tmpl.shape}")

    if mask_mode == "fill":
        zooms = np.asarray(tmpl_img.header.get_zooms()[:3], dtype=float)
        core_vox = int(round(core_erode_mm / float(zooms.min()))) if core_erode_mm > 0 else 0
        band_vox = int(round(band_mm / float(zooms.min()))) if band_mm > 0 else 0
        filled, qc = fill_subject_mask(vols["brainmask"] > 0.5, template_brain_mask(tmpl, template_mask_path),
                                       core_vox, band_vox)
        adc_info.update(qc)
        if qc["core_outside_subject_pct"] > 5:
            warnings.warn(f"{dwi_path}: {qc['core_outside_subject_pct']}% of the template core lies outside the "
                          "subject mask - check the affine alignment / brain mask")
        vols["brainmask_native"] = (vols["brainmask"] > 0.5).astype(np.float32)   # kept for QC
        vols["brainmask"] = filled.astype(np.float32)
        for k in ("dwi", "adc", "b0"):
            vols[k] = np.clip(vols[k], 0, None) * filled
        vols["w"] = lesion_weight(torch.from_numpy(vols["dwi"]), torch.from_numpy(vols["adc"]),
                                  torch.from_numpy(filled.astype(np.float32)), w_slope, w_offset, w_robust).numpy()
    vols["brainmask"] = (vols["brainmask"] > 0.5).astype(np.float32)
    if "lesion" in vols:
        vols["lesion"] = (vols["lesion"] > 0.5).astype(np.float32)
    vols["w"] = np.where(vols["brainmask"] > 0, np.clip(vols["w"], 0, 1), 1.0).astype(np.float32)
    for k in ("dwi", "adc", "b0"):
        vols[k] = np.clip(vols[k], 0, None) * vols["brainmask"]
    return {"volumes": vols, "template": tmpl, "template_img": tmpl_img, "mask_mode": mask_mode,
            "adc_scale": scale, "adc_info": adc_info, "transforms": transforms}
