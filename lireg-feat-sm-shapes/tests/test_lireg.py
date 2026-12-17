import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lireg import (RegNet, SynthConfig, SynthEngine, grad_loss, integrate_svf, jacobian_determinant,
                   lesion_excluded_dice_loss, lesion_weight, lncc_loss, mind_loss, synth_b0, warp)
from lireg.physics import detect_adc_scale, guess_adc_scale, infer_adc_scale
from lireg.transforms import smooth_noise

S = (32, 40, 32)


def test_synth_b0_inverts_monoexponential():
    s0 = torch.rand(*S) + 0.1
    adc = torch.rand(*S) * 3e-3
    dwi = s0 * torch.exp(-1000 * adc)
    assert torch.allclose(synth_b0(dwi, adc), s0, rtol=1e-4)
    # ADC clipped at 3.5e-3
    assert torch.allclose(synth_b0(torch.ones(1), torch.tensor([1.0])), torch.exp(torch.tensor(3.5)))


def test_lesion_weight_downweights_restricted_diffusion():
    dwi = torch.full(S, 1.0) + 0.05 * torch.randn(S)
    adc = torch.full(S, 0.8e-3) + 0.05e-3 * torch.randn(S)
    les = torch.zeros(S, dtype=torch.bool)
    les[10:16, 10:16, 10:16] = True
    dwi[les] = 2.0
    adc[les] = 0.4e-3
    w = lesion_weight(dwi, adc, torch.ones(S))
    assert w[les].mean() < 0.1 and w[~les].mean() > 0.6
    assert (w >= 0).all() and (w <= 1).all()


@pytest.mark.parametrize("unit", [1.0, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
def test_adc_scale_from_tissue_median(unit):
    torch.manual_seed(0)
    brain = 0.6e-3 + 0.5e-3 * torch.rand(*S)            # parenchyma, median ~0.85e-3 mm^2/s
    brain[:6] = 3.0e-3                                  # some CSF
    brain[10:20, 10:20, 10:20] = 0.4e-3                 # large lesion
    mask = torch.zeros(S)
    mask[2:30, 2:38, 2:30] = 1
    stored = brain * mask / unit                        # background 0, stored in the scanner's unit
    scale, med, ok = detect_adc_scale(stored, mask)
    assert scale == unit and ok and 0.4e-3 < med < 2.0e-3
    assert guess_adc_scale(stored) == unit              # also without a mask (adc > 0)


def _dwi_adc_phantom(seed=0):
    """Head phantom: parenchyma (0.7/0.95e-3), ventricles (3.0e-3), lesion (0.45e-3); b=1000 trace DWI."""
    rng = np.random.default_rng(seed)
    sh = (48, 56, 40)
    z, y, x = np.meshgrid(*[np.linspace(-1, 1, n) for n in sh], indexing="ij")
    brain = z ** 2 + y ** 2 + x ** 2 < 0.75
    ven = (z / 0.3) ** 2 + (y / 0.15) ** 2 + (x / 0.4) ** 2 < 1
    les = brain & ((z - 0.3) ** 2 + (y - 0.4) ** 2 + x ** 2 < 0.04)
    adc = np.where(brain, np.where(rng.random(sh) < 0.5, 0.7e-3, 0.95e-3), 0.0)
    adc[ven] = 3.0e-3
    adc[les] = 0.45e-3
    adc = adc * (1 + 0.05 * rng.standard_normal(sh)) * brain
    s0 = np.where(brain, 1000.0, 0.0)
    s0[ven] = 1800.0
    dwi = s0 * np.exp(-1000 * adc) + np.abs(15 * rng.standard_normal(sh))
    return dwi, adc, brain, ven


@pytest.mark.parametrize("unit", [1.0, 1e-3, 1e-6, 1e-7])
def test_infer_adc_scale_standard_units(unit):
    dwi, adc, _, _ = _dwi_adc_phantom()
    sc = infer_adc_scale(adc / unit, dwi)
    assert sc["method"] == "unit" and sc["ok"] and sc["scale"] == unit and sc["csf_tissue_ratio"] > 2.5


def test_infer_adc_scale_fits_non_standard_factor():
    dwi, adc, brain, ven = _dwi_adc_phantom()
    stored = adc * 3.1e7                                   # rescaled by a converter: no power of ten fits
    sc = infer_adc_scale(stored, dwi)
    assert sc["method"] == "fitted" and sc["ok"]
    assert 0.7e-3 < sc["tissue_median_raw"] * sc["scale"] < 0.9e-3
    assert 2.5e-3 < np.median(stored[ven]) * sc["scale"] < 4.0e-3


def test_infer_adc_scale_rejects_exp_adc_map():
    dwi, adc, brain, _ = _dwi_adc_phantom()
    eadc = np.where(brain, 65535 * np.exp(-1000 * adc), 0.0)  # CSF dark, lesion bright
    sc = infer_adc_scale(eadc, dwi)
    assert sc["method"] == "ambiguous" and not sc["ok"] and sc["csf_tissue_ratio"] < 1


def test_adc_scale_ambiguous_flagged():
    _, _, ok = detect_adc_scale(torch.full(S, 3.0e-3 * 10 ** 0.5))  # half a decade off
    assert not ok


def test_warp_identity_and_translation():
    x = torch.rand(1, 1, *S)
    assert torch.allclose(warp(x, torch.zeros(1, 3, *S)), x, atol=1e-5)
    d = torch.zeros(1, 3, *S)
    d[:, 1] = 2.0
    y = warp(x, d)
    assert torch.allclose(y[0, 0, :, :-2], x[0, 0, :, 2:], atol=1e-5)


def test_svf_integration_is_diffeomorphic():
    svf = smooth_noise(1, 3, S, 8, std=4.0)
    jac = jacobian_determinant(integrate_svf(svf, 7))
    assert (jac > 0).float().mean() > 0.999


@pytest.mark.parametrize("seg", [False, True])
def test_synth_engine(seg):
    maps = None
    if seg:
        m = np.zeros(S, dtype=np.int64)
        m[4:28, 4:36, 4:28] = 2
        m[8:24, 8:32, 8:24] = 41
        m[12:20, 12:28, 12:20] = 17
        maps = [m]
    eng = SynthEngine(SynthConfig(shape=S, n_labels=8, lesion_prob=1.0, lesion_radius=(2, 5)), maps, "cpu")
    b = eng.sample(2)
    assert b["moving"].shape == (2, 3, *S) and b["fixed"].shape == (2, 1, *S)
    assert b["moving_labels"].max() < eng.n_labels and b["fixed_labels"].max() < eng.n_labels
    for k in ("moving", "fixed"):
        assert torch.isfinite(b[k]).all() and b[k].min() >= 0 and b[k].max() <= 1
    les = b["lesion"] > 0
    assert les.any()


def test_lesion_joint_contrast_rule():
    """Lesion insertion rule itself (degradations off): DWI up and ADC down vs the same label."""
    torch.manual_seed(0)
    cfg = SynthConfig(shape=S, n_labels=6, lesion_prob=1.0, lesion_radius=(4, 8), texture_std=0.0,
                      epi_prob=0.0, psf_prob=0.0, bias_prob=0.0, noise_std=(0.0, 0.0),
                      lesion_mix=(("acute", 1.0),))   # the rule tested here is the acute one
    b = SynthEngine(cfg, device="cpu").sample(2)
    les = b["lesion"] > 0
    dwi, adc, lab = b["moving"][:, 1:2], b["moving"][:, 2:3], b["moving_labels"]
    strict, n = 0, 0
    for bi in range(lab.shape[0]):
        for k in lab[bi][les[bi]].unique().tolist():
            inl, out = les[bi] & (lab[bi] == k), ~les[bi] & (lab[bi] == k)
            if k == 0 or inl.sum() < 10 or out.sum() < 10:
                continue
            d_in, d_out = dwi[bi][inl].mean(), dwi[bi][out].mean()
            a_in, a_out = adc[bi][inl].mean(), adc[bi][out].mean()
            assert d_in >= d_out - 1e-6 and a_in <= a_out + 1e-6  # >= : percentile clipping can tie at 0/1
            strict += int(d_in > d_out) + int(a_in < a_out)
            n += 2
    assert n > 0 and strict >= n // 2


def test_model_losses_and_backward():
    eng = SynthEngine(SynthConfig(shape=S, n_labels=6), device="cpu")
    b = eng.sample(1)
    model = RegNet(enc=(8, 8, 8, 8), dec=(8, 8, 8, 8), extra=(8,))
    disp, svf = model(b["moving"], b["fixed"])
    assert disp.shape == (1, 3, *S)
    assert disp.abs().max() < 1e-2  # near-identity at init
    l = lesion_excluded_dice_loss(disp, b["moving_labels"], b["fixed_labels"], b["lesion"], eng.n_labels)
    l = l + grad_loss(disp)
    w = torch.rand(1, 1, *S)
    warped = warp(b["moving"][:, :1], disp)
    l = l + mind_loss(warped, b["fixed"], w) + lncc_loss(warped, b["fixed"], w)
    assert torch.isfinite(l)
    l.backward()
    assert model.flow.weight.grad is not None and model.flow.weight.grad.abs().sum() > 0


def test_lesion_voxels_do_not_affect_dice():
    n = 4
    lab = torch.randint(1, n, (1, 1, *S))
    les = torch.zeros(1, 1, *S)
    les[..., 5:15, 5:15, 5:15] = 1
    lab2 = lab.clone()
    lab2[les > 0] = (lab2[les > 0] % (n - 1)) + 1  # corrupt labels only inside the lesion
    d0 = torch.zeros(1, 3, *S)
    assert lesion_excluded_dice_loss(d0, lab2, lab, les, n).item() < 1e-4


def test_overfit_one_synthetic_pair():
    torch.manual_seed(0)
    eng = SynthEngine(SynthConfig(shape=S, n_labels=6, def_std=2.0, def_res=8), device="cpu")
    b = eng.sample(1)
    model = RegNet(enc=(8, 16, 16, 16), dec=(16, 16, 16, 16), extra=(8,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(60):
        disp, _ = model(b["moving"], b["fixed"])
        l = lesion_excluded_dice_loss(disp, b["moving_labels"], b["fixed_labels"], b["lesion"], eng.n_labels)
        opt.zero_grad()
        (l + 0.1 * grad_loss(disp)).backward()
        opt.step()
        losses.append(l.item())
    assert losses[-1] < losses[0] - 0.02


@pytest.mark.parametrize("sim", ["mind", "lncc"])
def test_stage2_weight_does_not_receive_gradient(sim):
    """phi must be trained by the similarity only, not by moving the w(x) weight map around."""
    from lireg.losses import weighted_similarity_loss
    torch.manual_seed(0)
    mov, fix = torch.rand(1, 1, *S), torch.rand(1, 1, *S) + 0.1
    w = torch.rand(1, 1, *S)
    disp = (smooth_noise(1, 3, S, 8, std=1.0)).requires_grad_(True)
    weighted_similarity_loss(mov, fix, w, disp, sim).backward()
    g_fn = disp.grad.clone()
    # reference: same loss with the weight map frozen at its current warped value
    d2 = disp.detach().clone().requires_grad_(True)
    weight = (warp(w, d2.detach()) * (fix > 0).float())
    (mind_loss if sim == "mind" else lncc_loss)(warp(mov, d2), fix, weight).backward()
    assert torch.allclose(g_fn, d2.grad, atol=1e-7)


def test_lesion_volume_loss_penalises_compression_only_in_lesion():
    from lireg.losses import lesion_volume_loss
    w = torch.ones(1, 1, *S)
    w[..., 10:20, 10:20, 10:20] = 0.0                     # lesion region (w ~ 0)
    assert lesion_volume_loss(torch.zeros(1, 3, *S), w).item() == 0.0
    grid = torch.stack(torch.meshgrid(*[torch.arange(s, dtype=torch.float32) for s in S], indexing="ij"))
    c = torch.tensor([15.0, 15.0, 15.0]).view(3, 1, 1, 1)
    zoom = (0.3 * (grid - c))[None]                       # uniform scaling -> log|J| != 0 everywhere
    assert lesion_volume_loss(zoom, w).item() > 0.05
    w_far = torch.ones(1, 1, *S)                          # no lesion -> no penalty, whatever phi does
    assert lesion_volume_loss(zoom, w_far).item() == 0.0


@pytest.mark.parametrize("ltype,dwi_dir,adc_dir,b0_dir", [
    ("acute", 1, -1, 0), ("subacute", 1, 0, 1), ("chronic", 0, 1, 1)])
def test_lesion_type_signatures(ltype, dwi_dir, adc_dir, b0_dir):
    """+1: lesion brighter than the same label, -1: darker, 0: not checked / roughly unchanged."""
    torch.manual_seed(1)
    cfg = SynthConfig(shape=S, n_labels=6, lesion_prob=1.0, lesion_radius=(4, 8), texture_std=0.0,
                      epi_prob=0.0, psf_prob=0.0, bias_prob=0.0, noise_std=(0.0, 0.0),
                      lesion_mix=((ltype, 1.0),))
    b = SynthEngine(cfg, device="cpu").sample(2)
    les, lab = b["lesion"] > 0, b["moving_labels"]
    ratios = {0: [], 1: [], 2: []}  # b0, dwi, adc: lesion mean / same-label mean
    for bi in range(lab.shape[0]):
        for k in lab[bi][les[bi]].unique().tolist():
            inl, out = les[bi] & (lab[bi] == k), ~les[bi] & (lab[bi] == k)
            if k == 0 or inl.sum() < 10 or out.sum() < 10:
                continue
            for c in ratios:
                ch = b["moving"][bi, c:c + 1]
                ratios[c].append((ch[inl].mean() / ch[out].mean().clamp_min(1e-6)).item())
    assert ratios[1], "no usable lesion/label overlap"
    med = {c: float(np.median(v)) for c, v in ratios.items()}
    for c, d in ((0, b0_dir), (1, dwi_dir), (2, adc_dir)):
        if d > 0:
            assert med[c] > 1.05, (ltype, c, med)
        if d < 0:
            assert med[c] < 0.95, (ltype, c, med)
    if ltype == "subacute":
        assert 0.8 < med[2] < 1.25, med   # ADC pseudo-normal


def test_random_lesion_mix_runs():
    cfg = SynthConfig(shape=S, n_labels=6, lesion_prob=1.0,
                      lesion_mix=(("acute", 1), ("subacute", 1), ("chronic", 1), ("random", 1)))
    b = SynthEngine(cfg, device="cpu").sample(3)
    assert torch.isfinite(b["moving"]).all()


def test_fill_mask_mode_keeps_boundary_and_fills_holes(tmp_path):
    """mask_mode='fill': holes / deep gaps in the subject mask are filled, the subject's outer boundary is kept
    (an atrophic brain is not inflated to the template shape)."""
    import nibabel as nib
    from lireg.preprocess import prepare_subject
    sh = (24, 28, 24)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in sh], indexing="ij")).astype(float)
    c = np.array([(s - 1) / 2 for s in sh]).reshape(3, 1, 1, 1)
    ell = lambda r: (((g - c) / np.array(r, dtype=float).reshape(3, 1, 1, 1)) ** 2).sum(0) < 1
    tmpl_brain = ell((10, 12, 10))
    subj_brain = ell((8, 10, 8))                   # smaller than the template (atrophy)
    aff = np.eye(4)
    s0 = np.where(subj_brain, 1.0, 0.0)
    adc = np.where(subj_brain, 0.8e-3, 0.0)
    dwi = s0 * np.exp(-1000 * adc)
    holey = subj_brain.copy()
    holey[11:13, 13:, 6:18] = False                # deep gap from the anterior surface to the centre (midline)
    holey[6:9, 8:11, 9:12] = False                 # enclosed hole
    for name, arr in (("t", tmpl_brain * 100.0), ("dwi", dwi), ("adc", adc), ("m", holey.astype(np.uint8))):
        nib.save(nib.Nifti1Image(arr.astype(np.float32), aff), str(tmp_path / f"{name}.nii.gz"))
    kw = dict(brain_mask_path=str(tmp_path / "m.nii.gz"), affine=False, adc_scale=1.0)
    args = (str(tmp_path / "dwi.nii.gz"), str(tmp_path / "adc.nii.gz"), str(tmp_path / "t.nii.gz"))
    nat = prepare_subject(*args, **kw)
    fil = prepare_subject(*args, mask_mode="fill", core_erode_mm=4.0, **kw)
    m = fil["volumes"]["brainmask"] > 0
    gap = subj_brain & ~holey
    deep = gap & (np.abs(g[1] - c[1, 0, 0, 0]) < 4)          # deep part of the gap + the enclosed hole region
    assert nat["volumes"]["dwi"][gap].max() == 0            # native mode: the gap cuts the data
    assert m[deep].all() and m[6:9, 8:11, 9:12].all()       # fill mode: deep gap and enclosed hole filled
    assert fil["volumes"]["dwi"][deep].min() > 0            # ... with the original signal
    assert not (m & ~subj_brain).any()                      # boundary kept: nothing added outside the subject brain
    assert m.sum() < tmpl_brain.sum()                       # not inflated to the template shape
    assert np.all(fil["volumes"]["w"][~m] == 1.0)
    assert fil["adc_info"]["core_outside_subject_pct"] < 5


def test_template_mask_hole_open_in_3d_is_filled():
    """A hole in the template brain mask that connects to the outside in 3D (a CSF channel) is still filled."""
    from lireg.preprocess import template_brain_mask
    sh = (24, 28, 24)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in sh], indexing="ij")).astype(float)
    c = np.array([(s - 1) / 2 for s in sh]).reshape(3, 1, 1, 1)
    brain = (((g - c) / np.array([10, 12, 10.0]).reshape(3, 1, 1, 1)) ** 2).sum(0) < 1
    tm = brain.copy()
    tm[11:13, 9:11, :13] = False                    # channel from the centre down to the inferior surface
    from scipy import ndimage
    assert not ndimage.binary_fill_holes(tm)[11:13, 9:11, 8:13].all()   # 3D filling alone leaves it
    filled = template_brain_mask(tm * 100.0)
    assert filled[11:13, 9:11, 8:13].all()                              # per-slice filling closes it
    assert not (filled & ~brain).any()


def test_fill_mask_trims_non_brain_outside_band():
    """fill mode with band_vox: blobs far outside the template brain (orbits / sinus / EPI pile-up taken as brain by
    thresholding) are removed; a subject boundary slightly outside the template (within the band) is kept."""
    from lireg.preprocess import fill_subject_mask
    sh = (32, 40, 32)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in sh], indexing="ij")).astype(float)
    c = np.array([(s - 1) / 2 for s in sh]).reshape(3, 1, 1, 1)
    ell = lambda r, off=(0, 0, 0): (((g - c - np.array(off, float).reshape(3, 1, 1, 1))
                                     / np.array(r, float).reshape(3, 1, 1, 1)) ** 2).sum(0) < 1
    tmpl = ell((10, 13, 10))
    subj = ell((11, 14, 11))                                   # 1 voxel larger than the template: real brain
    eye = ell((3, 3, 3), (0, 17, -4))                          # detached blob in front of the brain
    pile = ell((2, 6, 2), (0, 12, -9)) & ~subj                 # protrusion far below/in front (pile-up)
    m, qc = fill_subject_mask(subj | eye | pile, tmpl, core_vox=4, band_vox=3)
    band = ndimage_dilate(tmpl, 3)
    assert not (m & ~band).any()                                # everything beyond the band removed (eye, pile-up)
    assert (eye & ~band).sum() > 100 and (pile & ~band).any()   # ... and the test blobs did reach beyond it
    assert (m & subj).sum() == subj.sum()                       # subject brain within the band fully kept
    assert qc["mask_trimmed_vox"] > 0
    m0, _ = fill_subject_mask(subj | eye | pile, tmpl, core_vox=4, band_vox=0)
    assert (m0 & eye).any()                                     # band off: previous behaviour


def ndimage_dilate(m, it):
    from scipy import ndimage
    return ndimage.binary_dilation(m, iterations=it)


# ------------------------------------------------------------------ SynthMorph sm-shapes / coverage
def _sm_cfg(**kw):
    base = dict(shape=(32, 40, 32), lesion_prob=0.0, epi_prob=0.0, psf_prob=0.0, bias_prob=0.0)
    base.update(kw)
    return SynthConfig(**base)


def test_synthmorph_shape_maps_fill_volume_with_all_labels():
    torch.manual_seed(0)
    eng = SynthEngine(_sm_cfg(shape_model="synthmorph", sm_num_labels=6, sm_num_maps=3), device="cpu")
    assert eng.sm_maps.shape == (3, 32, 40, 32) and eng.n_labels == 7
    for m in eng.sm_maps:
        assert m.min() >= 1 and set(m.unique().tolist()) == set(range(1, 7))   # no outline, all shapes
    lab = eng._base_labels(16)
    assert (lab > 0).all()
    flipped = [not any(torch.equal(lab[b, 0], m.long()) for m in eng.sm_maps) for b in range(16)]
    assert any(flipped) and not all(flipped)          # random subset of axes, sometimes none


def test_synthmorph_pair_and_fixed_intensities():
    torch.manual_seed(0)
    cfg = _sm_cfg(shape_model="synthmorph", pair_warp="synthmorph", fixed_model="synthmorph",
                  sm_num_labels=6, sm_num_maps=2)
    eng = SynthEngine(cfg, device="cpu")
    b = eng.sample(2)
    f = b["fixed"]
    assert torch.isfinite(f).all() and f.min() >= 0 and f.max() <= 1 and f.std() > 0.05
    d = eng._sm_pair_disp(2)
    assert d.shape == (2, 3, 32, 40, 32) and d.abs().max() > 0.5
    assert (jacobian_determinant(d) > 0).float().mean() > 0.99
    assert not torch.equal(b["fixed_labels"], b["moving_labels"])


def test_default_engine_unchanged_shape_model():
    eng = SynthEngine(_sm_cfg(), device="cpu")
    assert eng.sm_maps is None and (eng._base_labels(2) == 0).any()   # lireg shapes keep their outline


def test_partial_coverage_blanks_slab_and_labels():
    torch.manual_seed(1)
    b = SynthEngine(_sm_cfg(crop_prob=1.0, crop_max_frac=0.5, crop_axes=(2,)), device="cpu").sample(2)
    fov = b["fov"]
    assert (fov == 0).any() and (fov == 1).any()
    assert torch.equal(fov, fov[..., :1, :1, :].expand_as(fov))  # whole slabs along axis 2 only
    out = fov == 0
    assert b["moving"].expand(-1, 3, -1, -1, -1)[out.expand(-1, 3, -1, -1, -1)].abs().max() == 0
    assert (b["moving_labels"][out] == 0).all()


def test_dice_ignores_unimaged_part():
    n, sh = 4, (1, 1, 16, 16, 16)
    lab = torch.randint(1, n, sh)
    mov = lab.clone()
    mov[..., 12:] = 0                                            # top slab not imaged
    fov = torch.ones(sh)
    fov[..., 12:] = 0
    les = torch.zeros(sh)
    d0 = torch.zeros(1, 3, *sh[2:])
    assert lesion_excluded_dice_loss(d0, mov, lab, les, n).item() > 0.05
    assert lesion_excluded_dice_loss(d0, mov, lab, les, n, fov=fov).item() < 1e-4


def test_train_synth_sm_shapes_preset_runs(tmp_path):
    import subprocess
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "train_synth.py")
    r = subprocess.run([sys.executable, script, "--out", str(tmp_path), "--preset", "sm-shapes", "--shape", "32", "32",
                        "32", "--sm-num-maps", "2", "--iters", "2", "--save-every", "2", "--log-every", "1",
                        "--device", "cpu"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    ck = torch.load(tmp_path / "stage1_last.pt", weights_only=False)
    a = ck["extra"]["args"]
    assert a["shape_model"] == a["pair_warp"] == a["fixed_model"] == "synthmorph" and ck["extra"]["n_labels"] == 17


# ------------------------------------------------------------------ segmentation label maps: pairing (sm-brains)
def _two_maps(sh=(32, 40, 32)):
    a = np.full(sh, 2, np.int16)
    a[:8, :8, :8] = 1                      # corner marker
    b = np.full(sh, 4, np.int16)
    b[:8, :8, :8] = 3                      # same marker position, other labels
    for m in (a, b):
        m[:, :, -4:] = 0                   # some background
    return [a, b]


def test_label_map_pairs_from_different_subjects_flipped_together():
    torch.manual_seed(0)
    cfg = _sm_cfg(pair_subjects="different", label_flip="axes")
    eng = SynthEngine(cfg, _two_maps(), device="cpu")
    assert eng.label_maps.dtype == torch.uint8 and eng.n_labels == 5
    fa, fb = eng._label_map_pair(12)
    flipped = 0
    for k in range(12):
        la, lb = set(fa[k].unique().tolist()) - {0}, set(fb[k].unique().tolist()) - {0}
        assert la.isdisjoint(lb)                                   # two different maps
        ma = (fa[k] == 1) | (fa[k] == 3)
        mb = (fb[k] == 1) | (fb[k] == 3)
        assert torch.equal(ma, mb)                                  # identical flips
        flipped += int(not ma[0, :8, :8, :8].all())
    assert 0 < flipped < 12


def test_label_map_same_subject_mode():
    eng = SynthEngine(_sm_cfg(pair_subjects="same"), _two_maps(), device="cpu")
    fa, fb = eng._label_map_pair(4)
    assert torch.equal(fa, fb)


def test_train_synth_sm_brains_preset_runs(tmp_path):
    import subprocess
    import nibabel as nib
    seg = tmp_path / "segs"
    seg.mkdir()
    for i, m in enumerate(_two_maps((32, 32, 32))):
        nib.save(nib.Nifti1Image(m, np.eye(4)), str(seg / f"s{i}.nii.gz"))
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "train_synth.py")
    base = [sys.executable, script, "--out", str(tmp_path / "run"), "--preset", "sm-brains", "--shape", "32", "32", "32",
            "--iters", "2", "--save-every", "2", "--log-every", "1", "--device", "cpu"]
    r = subprocess.run(base, capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "--label-maps" in r.stderr                    # preset needs segmentations
    r = subprocess.run(base + ["--label-maps", str(seg / "*.nii.gz")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    a = torch.load(tmp_path / "run" / "stage1_last.pt", weights_only=False)["extra"]["args"]
    assert a["pair_subjects"] == "different" and a["label_flip"] == "axes" and a["sm_warp_std"] == 0.5
