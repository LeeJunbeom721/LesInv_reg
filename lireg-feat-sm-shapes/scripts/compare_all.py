#!/usr/bin/env python
"""Run scripts/compare_methods.py for every subject in a DWI folder + ADC folder, then summarize.

  python scripts/compare_all.py --dwi-dir Test_dwi --adc-dir Test_adc --out out/eval \\
      --template MNI152_T1_1mm_brain.nii.gz --template-mask MNI152_T1_1mm_brain_mask.nii.gz \\
      --model s1=runs/s1/stage1_last.pt --model s2=runs/s2/stage2_last.pt

Files are paired by subject id (make_subjects_csv.py rule: file name before the first "_").
Any option not listed below is passed on to compare_methods.py (--template, --model, --syn-iters, ...).
Each subject runs in its own process; a failed subject is reported and skipped. Subjects that already
have <out>/cmp/<id>/metrics.json are skipped, so a stopped run can simply be started again.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dwi-dir", required=True)
    p.add_argument("--adc-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lesion-dir", default=None, help="manual lesion masks (same subject ids)")
    p.add_argument("--reference", default=None, help="reference method for the summary (default: first model)")
    p.add_argument("--sep", default="_", help="subject id separator (make_subjects_csv.py)")
    p.add_argument("--index", default="0", help="subject id element (make_subjects_csv.py)")
    args, passthrough = p.parse_known_args()

    os.makedirs(os.path.join(args.out, "cmp"), exist_ok=True)
    table = os.path.join(args.out, "subjects.csv")
    cmd = [sys.executable, os.path.join(HERE, "make_subjects_csv.py"), "--dwi-dir", args.dwi_dir,
           "--adc-dir", args.adc_dir, "--out", table, "--sep", args.sep, "--index", args.index]
    if args.lesion_dir:
        cmd += ["--lesion-dir", args.lesion_dir]
    if subprocess.run(cmd).returncode != 0:
        sys.exit(1)

    rows = list(csv.DictReader(open(table)))
    failed = []
    for i, r in enumerate(rows, 1):
        sid = r["id"]
        out = os.path.join(args.out, "cmp", sid)
        if os.path.isfile(os.path.join(out, "metrics.json")):
            print(f"== [{i}/{len(rows)}] {sid}: already done, skipped", flush=True)
            continue
        print(f"== [{i}/{len(rows)}] {sid} ({time.strftime('%H:%M:%S')})", flush=True)
        cmd = [sys.executable, os.path.join(HERE, "compare_methods.py"), "--dwi", r["dwi"], "--adc", r["adc"],
               "--out", out] + (["--lesion", r["lesion"]] if r.get("lesion") else []) + passthrough
        if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode != 0:
            print(f"== {sid}: FAILED", flush=True)
            failed.append(sid)

    cmd = [sys.executable, os.path.join(HERE, "summarize_eval.py"), "--runs", os.path.join(args.out, "cmp", "*"),
           "--out", os.path.join(args.out, "summary")] + (["--reference", args.reference] if args.reference else [])
    subprocess.run(cmd)
    print(f"summary: {os.path.join(args.out, 'summary', 'summary.md')}")
    if failed:
        print("failed subjects: " + ", ".join(failed))


if __name__ == "__main__":
    main()
