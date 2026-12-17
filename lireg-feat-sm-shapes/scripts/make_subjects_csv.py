#!/usr/bin/env python
"""Build subjects.csv by pairing NIfTI files found in a DWI folder and an ADC folder.

Subject id (default): the file name (or, for files inside per-subject subfolders, the subfolder
name) split on "_", element [0]:
    DWI/sub001_DWI_b1000.nii.gz -> "sub001"      DWI/sub001/whatever.nii.gz -> "sub001"
Change with --sep / --index (e.g. --index 1 for "study_sub001_dwi.nii.gz").
--sep "" switches to the older rule: strip modality words (dwi, adc, b1000, trace, mask, ...).

    python scripts/make_subjects_csv.py --dwi-dir DWI --adc-dir ADC --out subjects.csv
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

MODALITY = r"(dwi|adc|b0|b1000|b-1000|b_1000|trace|tracew|isotropic|iso|lesion|lesions|roi|seg|" \
           r"mask|brainmask|brain|map|img|image)"
_TOKEN = re.compile(rf"(?:^|(?<=[_\-.\s])){MODALITY}(?=$|[_\-.\s])", re.IGNORECASE)


def nifti_files(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))


def subject_key(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = list(rel.parts)
    parts[-1] = re.sub(r"\.nii(\.gz)?$", "", parts[-1], flags=re.IGNORECASE)
    cleaned = []
    for part in parts:
        part = _TOKEN.sub("", part)
        part = re.sub(r"[_\-.\s]+", "_", part).strip("_").lower()
        if part:
            cleaned.append(part)
    return "/".join(cleaned)


def split_key(path: Path, root: Path, sep: str, idx: int) -> str:
    first = path.relative_to(root).parts[0]
    first = re.sub(r"\.nii(\.gz)?$", "", first, flags=re.IGNORECASE)
    tokens = first.split(sep)
    if not -len(tokens) <= idx < len(tokens):
        sys.exit(f"error: '{first}' split on '{sep}' has no element [{idx}]")
    return tokens[idx]


def index(root: Path | None, name: str, sep: str = "_", idx: int = 0) -> dict:
    """subject key (lower-case, for matching) -> (path, subject id as written)."""
    if root is None:
        return {}
    if not root.is_dir():
        sys.exit(f"error: {name} folder not found: {root}")
    out, dup = {}, {}
    for f in nifti_files(root):
        sid = split_key(f, root, sep, idx) if sep else subject_key(f, root).replace("/", "_")
        k = sid.lower()
        if k in out:
            dup.setdefault(k, [out[k][0]]).append(f)
        out[k] = (f, sid)
    if dup:
        msg = "\n".join(f"  {k}: " + ", ".join(str(p) for p in v) for k, v in dup.items())
        sys.exit(f"error: several {name} files map to the same subject id:\n{msg}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dwi-dir", required=True, type=Path)
    p.add_argument("--adc-dir", required=True, type=Path)
    p.add_argument("--lesion-dir", type=Path, default=None)
    p.add_argument("--mask-dir", type=Path, default=None, help="brain masks")
    p.add_argument("--out", type=Path, default=Path("subjects.csv"))
    p.add_argument("--sep", default="_", help='separator for the subject id (default "_"; "" = strip modality words)')
    p.add_argument("--index", type=int, default=0, help="which split element is the subject id (default 0)")
    args = p.parse_args()

    ix = lambda d, n: index(d, n, args.sep, args.index)
    dwi, adc = ix(args.dwi_dir, "DWI"), ix(args.adc_dir, "ADC")
    les, msk = ix(args.lesion_dir, "lesion"), ix(args.mask_dir, "mask")
    if not dwi:
        sys.exit(f"error: no .nii/.nii.gz files in {args.dwi_dir}")

    ids = sorted(set(dwi) & set(adc))
    rows = []
    for k in ids:
        rows.append({"id": dwi[k][1], "dwi": os.path.abspath(dwi[k][0]), "adc": os.path.abspath(adc[k][0]),
                     "lesion": os.path.abspath(les[k][0]) if k in les else "",
                     "brainmask": os.path.abspath(msk[k][0]) if k in msk else ""})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "dwi", "adc", "lesion", "brainmask"])
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {args.out} with {len(rows)} subjects")
    for name, d in (("DWI", dwi), ("ADC", adc)):
        missing = sorted(set(d) - set(ids))
        if missing:
            print(f"warning: {len(missing)} {name} file(s) without a matching partner (skipped):")
            for k in missing[:20]:
                print(f"  {d[k][0]}")
    for name, d in (("lesion", les), ("mask", msk)):
        if d:
            print(f"{name}: matched {sum(k in d for k in ids)}/{len(ids)}")


if __name__ == "__main__":
    main()
