# LIReg — Lesion-invariant DWI/ADC → template registration

**한국어** | [English](README.en.md)

급성 뇌경색 DWI/ADC를 MNI template로 정합하는 프레임워크. 기여는 backbone이 아니라
**입력(물리 기반 합성 b0 + DWI + ADC)** 과 **학습 방식(합성 엔진 + 병변 제외 loss)** 에 있다.

```
DWI(b1000), ADC ─▶ ① 물리 모듈 ─▶ b0_syn, w(x)
                         │
                skull strip + affine(MNI)
                         │
       [b0_syn, DWI, ADC] + template ─▶ ② RegNet (SVF → scaling&squaring → φ)
                         │
           φ로 DWI·ADC·병변 mask를 MNI로 warp
## 설치

```bash
pip install -r requirements.txt          # torch, numpy, scipy, nibabel
pip install antspyx                      # affine 정합 (선택, --no-affine면 불필요)
# skull strip: FreeSurfer mri_synthstrip이 PATH에 있으면 자동 사용
```

## 사용법

```bash
# 1단계: 합성 데이터만으로 사전학습
python scripts/train_synth.py --out runs/s1 --shape 160 192 160 --iters 100000   # 기본: --lesion-mix typed+random --norm-mode median
#   뇌 분할 label 사용 (template 공간에 affine 정렬된 aseg/SynthSeg 등):
python scripts/train_synth.py --out runs/s1 --label-maps "segs/*.nii.gz"
#   SynthMorph sm-shapes (저자 demo / matt-kh/synthmorph-torch와 동일): 16개 도형이 영상 전체를 채우는 라벨 지도 40개,
#   같은 지도를 무작위 축으로 뒤집고 각각 다른 변형(labels_to_image), 고정 영상은 labels_to_image 밝기. 이동 영상은 DWI/ADC 물리 유지
python scripts/train_synth.py --out runs/s1_sm --preset sm-shapes
#   개별 조절: --shape-model / --pair-warp / --fixed-model {lireg,synthmorph}, --sm-num-labels 16, --sm-num-maps 40
#   촬영 범위 잘림 학습(별도, 기본 꺼짐): --crop-prob 0.5 --crop-max-frac 0.3 (잘린 부분은 손실에서 제외)
#   SynthMorph sm-brains: 실제 뇌 분할 지도로 학습, 쌍마다 서로 다른 두 사람의 지도(같은 축으로 함께 뒤집기),
#   labels_to_image 변형(SVF scale 16, std 0.5)과 밝기 (voxelmorph v0.2 train_synthmorph.py 기본값)
#   예: neurite-oasis (https://huggingface.co/datasets/DalcaLab/neurite-oasis, 414명, 1 mm affine 정렬, 160x192x224)
python scripts/train_synth.py --out runs/s1_oasis --preset sm-brains --label-maps "oasis/*/aligned_seg35.nii.gz" --shape 160 192 224
#   개별 조절: --pair-subjects {same,different} --label-flip {lr,axes} --sm-warp-std 0.5 --sm-warp-res 16

# 2단계(선택): 실제 DWI/ADC로 unsupervised fine-tune
python scripts/preprocess.py --csv subjects.csv --template MNI152_T1_1mm_brain.nii.gz --out prep/
python scripts/finetune.py --init runs/s1/stage1_last.pt --data prep/ \
       --template MNI152_T1_1mm_brain.nii.gz --out runs/s2 --sim mind

# 추론
python scripts/register.py --model runs/s2/stage2_last.pt --dwi sub_dwi.nii.gz --adc sub_adc.nii.gz \
       --template MNI152_T1_1mm_brain.nii.gz --lesion sub_lesion.nii.gz --out out/sub
# 피험자 뇌 마스크에 구멍이 있으면: 경계는 유지하고 구멍만 메움 (MNI 뇌 마스크 안쪽을 이용)
python scripts/register.py ... --mask-mode fill --template-mask MNI152_T1_1mm_brain_mask.nii.gz
python scripts/preprocess.py ... --mask-mode fill --template-mask MNI152_T1_1mm_brain_mask.nii.gz
# 두개저 높이에서 눈확·부비동·EPI 왜곡 신호가 뇌로 잡히면: MNI 뇌 바깥 N mm(--band-mm, 기본 6) 밖은 잘라냄
```

`subjects.csv`: `id,dwi,adc[,lesion][,brainmask]`. 직접 쓰거나, `DWI/`·`ADC/` 폴더에서 파일 이름으로 자동 생성:

```bash
python scripts/make_subjects_csv.py --dwi-dir DWI --adc-dir ADC --out subjects.csv   # --lesion-dir, --mask-dir 선택
```

피험자 ID는 파일명(하위 폴더면 폴더명)을 `_`로 나눈 `[0]` (예: `P001_DWI_b1000.nii.gz` → `P001`). 다르면 `--sep`, `--index`로 변경.

`ADC/`, `DWI/`, `subjects.csv`, NIfTI 파일은 `.gitignore`에 들어 있어 환자 데이터가 push되지 않음.

출력(`out/sub`): `dwi_mni, adc_mni, b0_mni, w_mni, lesion_mni, brainmask_mni, disp(X,Y,Z,3 voxel), jacobian`,
affine 변환 파일, `stats.json`(folding 비율, Jacobian min/max, ADC 스케일과 적용 후 뇌 중앙값, `adc_scale_method`: `unit` 표준 단위 / `fitted` 비표준 배율을 DWI로 찾은 조직·뇌척수액에서 추정 / `ambiguous` ADC 지도가 아닐 수 있음).



## ANTs와 비교·정량 평가 (정답 없이)
```bash
# 피험자마다: affine만 / lireg 모델(여러 개 가능) / ANTs SyN / ANTs SyN + 병변 제외를 같은 affine에서 실행
python scripts/compare_methods.py --dwi DWI/P001.nii.gz --adc ADC/P001.nii.gz \
    --template MNI152_T1_1mm_brain.nii.gz --template-mask MNI152_T1_1mm_brain_mask.nii.gz \
    --model s1=runs/s1/stage1_last.pt --model s2=runs/s2/stage2_last.pt --out out/cmp/P001
# 전체 요약: 중앙값[IQR], 기준 방법과의 Wilcoxon 부호순위 검정, 이긴 피험자 수(wins)
python scripts/summarize_eval.py --runs "out/cmp/*" --out out/eval_summary --reference s1

# 폴더 전체를 한 번에 (피험자별 실행 + 요약, 끝난 피험자는 건너뜀; 병변 마스크 폴더는 --lesion-dir)
python scripts/compare_all.py --dwi-dir DWI --adc-dir ADC --out out/eval --template MNI152_T1_1mm_brain.nii.gz \
    --template-mask MNI152_T1_1mm_brain_mask.nii.gz --model s1=runs/s1/stage1_last.pt --model s2=runs/s2/stage2_last.pt
```
- 지표: 뇌실 Dice·표면거리(피험자 ADC > 1.9e-3 vs 템플릿 T1 어두운 부분, 같은 영역·같은 부피), 뇌 경계 Dice·HD95,
  병변 부피 비율(비선형 정합 후/전)·병변 |log J| 지수(병변 / 뇌 전체), 접힘 %, Jacobian 분포, 피험자 간 b0 NCC(`cohort_ncc`), 시간.
- 병변 마스크는 DWI 고신호로 자동 생성(`masks/lesion_affine.nii.gz` 확인). 수동 마스크가 있으면 `--lesion`.
- 출력: `metrics.json`, `qc.png`(방법별 b0와 템플릿 뇌·뇌실·병변 윤곽), `<방법>/b0_mni, lesion_mni, jacobian`(`--save-disp`: 변위장).
- ANTs 설정: `--syn-iters 70,50,20`(기본), `--syn-metric mattes|CC`.

## 테스트
```bash
python -m pytest -q tests
```
물리 역변환, w(x) 병변 downweight, SVF diffeomorphism, 합성 엔진의 결합 대비, 병변 voxel의 Dice 무영향,
단일 쌍 overfit 등을 확인.

## 참고문헌

- Hoffmann M, Billot B, Greve DN, Iglesias JE, Fischl B, Dalca AV. SynthMorph: learning contrast-invariant registration without acquired images. *IEEE TMI* 2022;41:543–558.
- Hoffmann M, Hoopes A, Greve DN, Fischl B, Dalca AV. Anatomy-aware and acquisition-agnostic joint registration with SynthMorph. *Imaging Neuroscience* 2024;2:1–33.
