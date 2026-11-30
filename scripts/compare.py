"""Paired EP2 comparison of two arms over every fold that has both endpoints.

    python scripts/compare.py --runs /work/data/clean/runs --cand B01 --ctrl B00 [--json out.json]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom.eval.stats import report  # noqa: E402


def rows(runs, arm):
    """EP2 rows of a trained arm (foldN/ARM/ep2/rows.json) or of a frozen readout (foldN/readouts/ARM/)."""
    out = []
    paths = sorted(glob.glob(os.path.join(runs, "fold*", arm, "ep2", "rows.json")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(runs, "fold*", "readouts", arm, "rows.json")))
    for p in paths:
        out += json.load(open(p))["rows"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    cand, ctrl = rows(a.runs, a.cand), rows(a.runs, a.ctrl)
    folds = sorted({r["fold"] for r in cand} & {r["fold"] for r in ctrl})
    cand = [r for r in cand if r["fold"] in folds]
    ctrl = [r for r in ctrl if r["fold"] in folds]
    rep = report(cand, ctrl)
    print(f"{a.cand} - {a.ctrl}, folds {folds}, {len(cand)} rows (descriptive; patient-cluster bootstrap)")
    for k, s in rep.items():
        print(f"  {k:8} patients {s['n_patients']:2d}  delta {s['mean_delta']:+6.2f} pp  "
              f"CI95 [{s['ci95'][0]:+6.2f}, {s['ci95'][1]:+6.2f}]  W/L {s['wins']}/{s['losses']}  "
              f"pooled {100 * s['pooled_dice']['ctrl']:.1f} -> {100 * s['pooled_dice']['cand']:.1f}")
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
