import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from lireg import evaluation as ev
from test_lireg import _dwi_adc_phantom

Z = (2.0, 2.0, 2.0)


def _ball(shape, c, r):
    g = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    return sum((g[i] - c[i]) ** 2 for i in range(3)) <= r ** 2


def _case(shift=0):
    sh = (40, 44, 36)
    tb = _ball(sh, (20, 22, 18), 15)
    tv = _ball(sh, (20, 22, 18), 4)
    tl = _ball(sh, (26, 26, 18), 3)
    roll = lambda m: np.roll(m, shift, axis=0)  # noqa: E731  subject moved by +shift voxels
    subj = {"brain": roll(tb), "csf": roll(tv), "lesion": roll(tl)}
    aff = np.diag([-2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = [40.0, -44.0, -36.0]
    t1 = np.where(tv, 0.2, 1.0) * tb                    # T1-like: ventricles dark
    tmpl = {"brain": tb, "t1": t1, "roi": _ball(sh, (20, 22, 18), 9), "affine": aff, "zooms": Z}
    return subj, tmpl, sh


def test_identity_is_perfect():
    subj, tmpl, sh = _case(0)
    m, _ = ev.evaluate_displacement(np.zeros((3, *sh), np.float32), subj, tmpl)
    assert m["vent_dice"] == 1.0 and m["vent_msd_mm"] == 0.0 and m["brain_dice"] == 1.0
    assert m["lesion_vol_ratio"] == 1.0 and m["fold_pct"] == 0.0 and m["logj_std"] < 1e-6


def test_shift_detected_and_recovered():
    subj, tmpl, sh = _case(3)
    m0, _ = ev.evaluate_displacement(np.zeros((3, *sh), np.float32), subj, tmpl)
    assert m0["vent_dice"] < 0.6 and 1.5 < m0["vent_msd_mm"] < 6.0 and 4.5 < m0["vent_hd95_mm"] < 7.5  # 6 mm shift
    d = np.zeros((3, *sh), np.float32)
    d[0] = 3.0                                                              # pull from x + 3
    m1, _ = ev.evaluate_displacement(d, subj, tmpl)
    assert m1["vent_dice"] > 0.99 and m1["brain_dice"] > 0.99 and abs(m1["lesion_vol_ratio"] - 1) < 0.02


def test_lesion_shrink_shows_in_volume_ratio_and_index():
    subj, tmpl, sh = _case(0)
    g = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in sh], indexing="ij")
    c = np.array([26, 26, 18], np.float32).reshape(3, 1, 1, 1)
    r = np.stack(g) - c
    dist = np.sqrt((r ** 2).sum(0))
    d = (r * 0.5 * np.exp(-(dist / 4.0) ** 2)).astype(np.float32)          # pull outward: lesion grows
    m, _ = ev.evaluate_displacement(d, subj, tmpl)
    assert m["lesion_vol_ratio"] < 0.8 and m["lesion_index"] > 2.0


def test_mirror_lr_about_world_x0():
    aff = np.diag([-2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = [90.0, -126.0, -72.0]
    m = np.zeros((91, 4, 4), bool)
    m[10] = True                                   # x = 70 mm
    out = ev.mirror_lr(m, aff)
    assert out[80].all() and out.sum() == m.sum()  # x = -70 mm


def test_auto_lesion_and_ventricles_on_phantom():
    dwi, adc, brain, ven = _dwi_adc_phantom()
    les_true = brain & (adc < 0.55e-3) & (adc > 0)
    dwi = np.where(les_true, dwi * 1.25, dwi)          # acute lesion: mild T2 rise on top of restriction
    les = ev.auto_lesion_mask(dwi, adc, brain, (3.0, 3.0, 3.0))
    v = ev.subject_csf(adc, brain)
    assert ev.dice(les, les_true) > 0.6
    assert ev.dice(v, ven & brain) > 0.8


def test_matched_template_csf_picks_darkest_in_roi():
    t1 = np.arange(1000, dtype=float).reshape(10, 10, 10)
    roi = np.zeros(t1.shape, bool)
    roi[5:] = True
    m = ev.matched_template_csf(t1, roi, 7)
    assert m.sum() == 7 and m[roi].sum() == 7 and t1[m].max() == 506


def test_pairwise_ncc():
    rng = np.random.default_rng(0)
    a = rng.random(1000)
    out = ev.pairwise_ncc([a, 2 * a + 1, -a], [np.ones(1000, bool)] * 3)
    assert out[0] == pytest.approx(0.0, abs=1e-9) and out[1] == pytest.approx(0.0, abs=1e-9)
    out2 = ev.pairwise_ncc([a, 2 * a + 1], [np.ones(1000, bool)] * 2)
    assert out2 == pytest.approx([1.0, 1.0])


def test_ants_warp_conversion_matches_ants():
    ants = pytest.importorskip("ants")
    sh, zooms = (40, 44, 36), (2.0, 1.5, 2.5)
    fixed = _ball(sh, (20, 22, 18), 12).astype(np.float32) + 0.5 * _ball(sh, (20, 22, 18), 5)
    moving = np.roll(fixed, (2, -1, 1), axis=(0, 1, 2)) * 1.0
    kw = dict(origin=(0.0, 0.0, 0.0), spacing=zooms, direction=np.eye(3))
    fi, mi = ants.from_numpy(fixed, **kw), ants.from_numpy(moving.astype(np.float32), **kw)
    reg = ants.registration(fi, mi, type_of_transform="SyNOnly", reg_iterations=(20, 10, 0))
    field = [t for t in reg["fwdtransforms"] if t.endswith(".nii.gz")][0]
    disp = ev.ants_warp_to_disp(ants.image_read(field).numpy(), zooms)
    ours = ev.warp_np(moving, disp)
    theirs = ants.apply_transforms(fi, mi, reg["fwdtransforms"]).numpy()
    inner = _ball(sh, (20, 22, 18), 14)
    assert np.abs(ours - theirs)[inner].max() < 0.05
    assert ev.dice(ours > 0.25, fixed > 0.25) > ev.dice(moving > 0.25, fixed > 0.25)
