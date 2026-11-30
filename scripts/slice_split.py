"""Predeclared B13 diagnostic (spec/b13-negative-query.md): from an arm's saved EP2 predictions, split false
positives into target-absent and target-present query slices and record recall, per query and organ.
The same code scores every arm, so B00 and B13 are compared on identical terms. Query labels are used for
scoring only; EP2 rows are not changed.

    python scripts/slice_split.py --raw <CHAOS>/Train_Sets/MR --runs /work/data/clean/runs --arms B00 B13
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom.data.folds import ep2_fold  # noqa: E402
from cleanroom.data.preprocess import prepare_eval_scan  # noqa: E402
from cleanroom.data.raw import list_patients, read_patient  # noqa: E402
from cleanroom.eval.ep2 import slice_split  # noqa: E402


def split_fold(runs, fold, arm, queries):
    d = os.path.join(runs, f"fold{fold}", arm, "ep2")
    preds = np.load(os.path.join(d, "predictions.npz"))
    rows = json.load(open(os.path.join(d, "rows.json")))["rows"]
    out = []
    for r in rows:
        q = queries[r["query"]]
        pred = preds[f"q{r['query']}_o{r['organ']}"]
        gt = q["label_native"] == r["organ"]
        if pred.shape != gt.shape:
            raise ValueError(f"fold {fold} {arm} q{r['query']} o{r['organ']}: shape {pred.shape} vs {gt.shape}")
        s = slice_split(pred, gt)
        if s["fp_absent"] + s["fp_present"] != r["fp"]:
            raise ValueError(f"fold {fold} {arm} q{r['query']} o{r['organ']}: FP split does not sum to EP2 FP")
        out.append({"fold": fold, "query": r["query"], "organ": r["organ"], "seen": r["seen"],
                    "dice": r["dice"], "fp": r["fp"], "fn": r["fn"], "tp": r["tp"], **s})
    json.dump({"arm": arm, "rows": out}, open(os.path.join(d, "slice_split.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    pats = list_patients(a.raw)
    for fold in a.folds:
        fd = ep2_fold(pats, fold)
        queries = {q: prepare_eval_scan(read_patient(a.raw, q)) for q in fd["queries"]}
        for arm in a.arms:
            rows = split_fold(a.runs, fold, arm, queries)
            rk = [r for r in rows if r["organ"] == 2]
            print(f"fold {fold} {arm} right kidney: fp_absent {sum(r['fp_absent'] for r in rk)} "
                  f"fp_present {sum(r['fp_present'] for r in rk)} of fp {sum(r['fp'] for r in rk)}")


if __name__ == "__main__":
    main()
