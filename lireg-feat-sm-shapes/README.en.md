# LIReg — Lesion-invariant DWI/ADC → template registration

[한국어](README.md) | **English**

A framework for registering acute-stroke DWI/ADC to the MNI template. The contribution lies not in
the backbone but in the **inputs (physics-based synthetic b0 + DWI + ADC)** and the **training
scheme (synthesis engine + lesion-excluded loss)**.

```
DWI(b1000), ADC ─▶ ① physics module ─▶ b0_syn, w(x)
                         │
                skull strip + affine (MNI)
                         │
       [b0_syn, DWI, ADC] + template ─▶ ② RegNet (SVF → scaling & squaring → φ)
                         │
           warp DWI · ADC · lesion mask to MNI with φ
```


## Installation

```bash
pip install -r requirements.txt          # torch, numpy, scipy, nibabel
pip install antspyx                      # affine registration (optional; not needed with --no-affine)
# skull strip: FreeSurfer's mri_synthstrip is used automatically if it is on PATH
```

## Usage

```bash
# Stage 1: pre-train on synthetic data only
python scripts/train_synth.py --out runs/s1 --shape 160 192 160 --iters 100000   # defaults: --lesion-mix typed+random --norm-mode median
#   with brain-segmentation labels (aseg/SynthSeg etc., affinely aligned to template space):
python scripts/train_synth.py --out runs/s1 --label-maps "segs/*.nii.gz"
#   SynthMorph sm-shapes (as in the authors' demo / matt-kh/synthmorph-torch): 40 label maps of 16 shapes filling the
#   volume, the same map flipped along random axes and warped twice (labels_to_image), labels_to_image fixed-image
#   intensities; the moving image keeps the DWI/ADC physics
python scripts/train_synth.py --out runs/s1_sm --preset sm-shapes
#   individual: --shape-model / --pair-warp / --fixed-model {lireg,synthmorph}, --sm-num-labels 16, --sm-num-maps 40
#   partial-coverage training (separate, off by default): --crop-prob 0.5 --crop-max-frac 0.3 (blanked part excluded from the loss)
#   SynthMorph sm-brains: real segmentations, each pair from two different subjects (flipped together along random axes),
#   labels_to_image warps (SVF scale 16, std 0.5) and intensities (voxelmorph v0.2 train_synthmorph.py defaults)
#   e.g. neurite-oasis (https://huggingface.co/datasets/DalcaLab/neurite-oasis, 414 subjects, 1 mm affine-aligned, 160x192x224)
python scripts/train_synth.py --out runs/s1_oasis --preset sm-brains --label-maps "oasis/*/aligned_seg35.nii.gz" --shape 160 192 224
#   individual: --pair-subjects {same,different} --label-flip {lr,axes} --sm-warp-std 0.5 --sm-warp-res 16

# Stage 2 (optional): unsupervised fine-tuning on real DWI/ADC
python scripts/preprocess.py --csv subjects.csv --template MNI152_T1_1mm_brain.nii.gz --out prep/
python scripts/finetune.py --init runs/s1/stage1_last.pt --data prep/ \
       --template MNI152_T1_1mm_brain.nii.gz --out runs/s2 --sim mind

# Inference
python scripts/register.py --model runs/s2/stage2_last.pt --dwi sub_dwi.nii.gz --adc sub_adc.nii.gz \
       --template MNI152_T1_1mm_brain.nii.gz --lesion sub_lesion.nii.gz --out out/sub
# if the subject brain mask has holes: keep its boundary, fill the holes (using the MNI brain-mask interior)
python scripts/register.py ... --mask-mode fill --template-mask MNI152_T1_1mm_brain_mask.nii.gz
python scripts/preprocess.py ... --mask-mode fill --template-mask MNI152_T1_1mm_brain_mask.nii.gz
# orbits / sinuses / skull-base EPI pile-up taken as brain: voxels more than --band-mm (default 6) outside the MNI brain are removed
```

`subjects.csv`: `id,dwi,adc[,lesion][,brainmask]`. Write it by hand, or generate it from `DWI/` and `ADC/` folders by filename:

```bash
python scripts/make_subjects_csv.py --dwi-dir DWI --adc-dir ADC --out subjects.csv   # optional --lesion-dir, --mask-dir
```

The subject id is the file name (or subfolder name) split on `_`, element `[0]` (e.g. `P001_DWI_b1000.nii.gz` → `P001`); change with `--sep`, `--index`.

`ADC/`, `DWI/`, `subjects.csv` and NIfTI files are in `.gitignore`, so patient data is never pushed.

Outputs (`out/sub`): `dwi_mni, adc_mni, b0_mni, w_mni, lesion_mni, brainmask_mni, disp (X,Y,Z,3 in voxels), jacobian`,
the affine transform files, and `stats.json` (folding fraction, Jacobian min/max, ADC scale and scaled brain median, `adc_scale_method`: `unit` standard unit / `fitted` non-standard factor fitted from DWI-defined parenchyma and CSF / `ambiguous` possibly not an ADC map).

## Comparison with ANTs / quantitative evaluation (no ground truth)
```bash
# per subject: affine only / lireg model(s) / ANTs SyN / ANTs SyN with the lesion excluded, all from the same affine
python scripts/compare_methods.py --dwi DWI/P001.nii.gz --adc ADC/P001.nii.gz \
    --template MNI152_T1_1mm_brain.nii.gz --template-mask MNI152_T1_1mm_brain_mask.nii.gz \
    --model s1=runs/s1/stage1_last.pt --model s2=runs/s2/stage2_last.pt --out out/cmp/P001
# cohort summary: median [IQR], Wilcoxon signed-rank vs the reference method, subjects won (wins)
python scripts/summarize_eval.py --runs "out/cmp/*" --out out/eval_summary --reference s1

# a whole folder at once (per-subject runs + summary, finished subjects skipped; manual lesion masks via --lesion-dir)
python scripts/compare_all.py --dwi-dir DWI --adc-dir ADC --out out/eval --template MNI152_T1_1mm_brain.nii.gz \
    --template-mask MNI152_T1_1mm_brain_mask.nii.gz --model s1=runs/s1/stage1_last.pt --model s2=runs/s2/stage2_last.pt
```
- Metrics: ventricle Dice / surface distance (subject ADC > 1.9e-3 vs dark template T1, same region, volume-matched),
  brain-outline Dice / HD95, lesion volume ratio (after / before the nonlinear warp) and lesion |log J| index (lesion / whole brain),
  folding %, Jacobian spread, between-subject b0 NCC (`cohort_ncc`), run time.
- Lesion mask: automatic from DWI hyperintensity (check `masks/lesion_affine.nii.gz`); a manual mask goes in `--lesion`.
- Outputs: `metrics.json`, `qc.png` (b0 per method with template brain / ventricle / lesion outlines), `<method>/b0_mni, lesion_mni, jacobian`
  (`--save-disp`: displacement).
- ANTs settings: `--syn-iters 70,50,20` (default), `--syn-metric mattes|CC`.

## Tests
```bash
python -m pytest -q tests
```
Checks the physics inversion, lesion down-weighting by w(x), SVF diffeomorphism, the joint contrast
produced by the synthesis engine, that lesion voxels do not affect Dice, single-pair overfitting, and more.

## References

- Hoffmann M, Billot B, Greve DN, Iglesias JE, Fischl B, Dalca AV. SynthMorph: learning contrast-invariant registration without acquired images. *IEEE TMI* 2022;41:543–558.
- Hoffmann M, Hoopes A, Greve DN, Fischl B, Dalca AV. Anatomy-aware and acquisition-agnostic joint registration with SynthMorph. *Imaging Neuroscience* 2024;2:1–33.
