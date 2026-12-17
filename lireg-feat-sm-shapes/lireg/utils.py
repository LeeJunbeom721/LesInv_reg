from __future__ import annotations

import numpy as np
import torch


def normalize(x: torch.Tensor, mask: torch.Tensor | None = None, lo: float = 0.005,
              hi: float = 0.995, mode: str = "percentile", median_to: float = 0.4) -> torch.Tensor:
    """Per-sample normalisation to [0, 1] inside ``mask`` (0 outside).

    mode "percentile": robust min-max between the lo / hi quantiles (default).
    mode "median"    : x * median_to / median(x in mask), clipped to [0, 1]. A bright lesion barely
                       moves the median, whereas it can move the upper quantile and so rescale the
                       whole channel (e.g. a T2-bright chronic lesion halving the b0 channel).
    mode "none"      : only masking.
    x, mask: (B, C, *S) or (C, *S) / (*S). Each sample and channel is normalised independently.
    """
    squeeze = x.dim() < 5
    if squeeze:
        x = x.reshape(1, -1, *x.shape[-3:])
        if mask is not None:
            mask = mask.reshape(1, -1, *mask.shape[-3:])
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        for c in range(x.shape[1]):
            v = x[b, c]
            m = mask[b, min(c, mask.shape[1] - 1)] > 0 if mask is not None else torch.ones_like(v, dtype=torch.bool)
            vals = v[m]
            if vals.numel() < 2:
                continue
            if vals.numel() > 1_000_000:
                vals = vals[torch.randint(0, vals.numel(), (1_000_000,), device=vals.device)]
            if mode == "none":
                out[b, c] = v * m
            elif mode == "median":
                med = vals.float().median().clamp_min(1e-12)
                out[b, c] = (v * (median_to / med)).clamp(0, 1) * m
            else:
                q = torch.quantile(vals.float(), torch.tensor([lo, hi], device=vals.device))
                out[b, c] = ((v - q[0]) / (q[1] - q[0]).clamp_min(1e-8)).clamp(0, 1) * m
    return out[0] if squeeze else out


def load_nifti(path):
    import nibabel as nib
    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=np.float32), img


def save_nifti(data, ref_img, path, dtype=np.float32):
    import nibabel as nib
    data = np.asarray(data, dtype=dtype)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(dtype)
    if data.ndim != len(hdr.get_data_shape()):
        hdr = None
    nib.save(nib.Nifti1Image(data, ref_img.affine, hdr), str(path))


def to_tensor(arr, device="cpu") -> torch.Tensor:
    """(*S) numpy -> (1, 1, *S) float tensor."""
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None, None].to(device)
