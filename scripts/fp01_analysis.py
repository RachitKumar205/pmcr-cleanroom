"""FP01 / CR11 analysis (spec/crr-mechanism-readouts.md) from saved margin histograms.

    python scripts/fp01_analysis.py --runs results/runs --out results/fp01.json \
        --arms FP01-B00 FP01-C01 FP01-C02 CR01-C02-native CR01-C02-bypass CR11-C02-center ...

Each arm tag names a readouts/<tag>/ directory holding fp01_hist.npz and rows.json for every fold. Reports,
for the unseen organ (and the seen organs pooled), EP2-threshold counts split by slice, ranking AUCs, FP at
matched pooled recall (targets: the reference arm's and C02's pooled recall at tau = 0) and FP at matched
per-patient recall (target: the reference arm's per-patient recall at tau = 0) with a patient bootstrap.
Descriptive only: thresholds chosen with query labels are a diagnostic, never a score.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom.eval import fp01  # noqa: E402

UNSEEN = 2


def load(runs, tag, folds):
    """{(fold, query, organ): {set: hist}} for one arm tag."""
    out = {}
    for f in folds:
        d = os.path.join(runs, f"fold{f}", "readouts", tag)
        z = np.load(os.path.join(d, "fp01_hist.npz"))
        rows = json.load(open(os.path.join(d, "rows.json")))["rows"]
        for r in rows:
            key = f"q{r['query']}_o{r['organ']}"
            hs = {s: z[f"{key}_{s}"] for s in fp01.SETS}
            fp01.check_against_row(hs, r)
            out[(f, r["query"], r["organ"])] = hs
    return out


def total(hlist):
    return {s: sum(h[s] for h in hlist) for s in fp01.SETS}


def by_patient(H, organs):
    d = defaultdict(list)
    for (f, q, o), hs in H.items():
        if o in organs:
            d[q].append(hs)
    return {q: total(v) for q, v in d.items()}


def patient_auc(H, organs, neg):
    per = defaultdict(list)
    for (f, q, o), hs in H.items():
        if o not in organs:
            continue
        negh = hs["neg_present"] + hs["neg_absent"] if neg == "all" else hs[neg]
        a = fp01.auc(hs["pos"], negh)
        if a is not None:
            per[q].append(a)
    vals = [np.mean(v) for v in per.values()]
    return float(np.mean(vals)) if vals else None


def bootstrap(diffs, n=10000, seed=2024):
    x = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(arms, ref, organs, matched_targets):
    out = {}
    pooled = {a: total([hs for (f, q, o), hs in H.items() if o in organs]) for a, H in arms.items()}
    for a, H in arms.items():
        res = {"tau0": fp01.at_threshold(pooled[a])}
        res["auc"] = {n: patient_auc(H, organs, n) for n in ("neg_absent", "neg_present", "all")}
        res["matched_pooled"] = {}
        for name, r in matched_targets.items():
            j = fp01.recall_edge(pooled[a]["pos"], r)
            res["matched_pooled"][name] = {"target_recall": r, **fp01.at_threshold(pooled[a], j)}
        out[a] = res
    # per-patient matching to the reference arm's own tau = 0 recall
    refp = by_patient(arms[ref], organs)
    for a, H in arms.items():
        pp = by_patient(H, organs)
        rows = []
        for q, hs in pp.items():
            target = fp01.at_threshold(refp[q])["recall"]
            if target is None:
                continue
            c = fp01.at_threshold(hs, fp01.recall_edge(hs["pos"], target))
            r0 = fp01.at_threshold(refp[q], fp01.recall_edge(refp[q]["pos"], target))   # same matching rule
            rows.append({"patient": q, "d_fp_absent": c["fp_absent"] - r0["fp_absent"],
                         "d_fp_present": c["fp_present"] - r0["fp_present"], "recall": c["recall"],
                         "ref_recall": target})
        out[a]["matched_patient"] = {
            "n": len(rows),
            "fewer_fp_absent": sum(r["d_fp_absent"] < 0 for r in rows),
            "fewer_fp_present": sum(r["d_fp_present"] < 0 for r in rows),
            "d_fp_absent": bootstrap([r["d_fp_absent"] for r in rows]),
            "d_fp_present": bootstrap([r["d_fp_present"] for r in rows]),
            "rows": rows}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--ref", default="FP01-B00")
    ap.add_argument("--recall-arm", default="FP01-C02")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = {t: load(a.runs, t, a.folds) for t in a.arms}
    res = {}
    for label, organs in (("unseen", {UNSEEN}), ("seen", {1, 3, 4})):
        ref_pool = total([hs for (f, q, o), hs in arms[a.ref].items() if o in organs])
        rc_pool = total([hs for (f, q, o), hs in arms[a.recall_arm].items() if o in organs])
        targets = {"ref_recall": fp01.at_threshold(ref_pool)["recall"],
                   "recall_arm_recall": fp01.at_threshold(rc_pool)["recall"]}
        res[label] = summarize(arms, a.ref, organs, targets)
    json.dump(res, open(a.out, "w"), indent=1)
    u = res["unseen"]
    print("unseen organ, pooled over folds")
    print(f"{'arm':24s} {'recall':>7s} {'FP absent':>10s} {'FP present':>10s} {'AUC abs':>8s} {'AUC pres':>8s}"
          f" | FP@ref-recall (abs/pres) | patients fewer FP abs/pres at matched recall")
    for t, r in u.items():
        z, m, mp = r["tau0"], r["matched_pooled"]["ref_recall"], r["matched_patient"]
        print(f"{t:24s} {z['recall']:7.3f} {z['fp_absent']:10d} {z['fp_present']:10d} "
              f"{r['auc']['neg_absent']:8.4f} {r['auc']['neg_present']:8.4f} | "
              f"{m['fp_absent']:>9d} / {m['fp_present']:<9d} | {mp['fewer_fp_absent']}/{mp['n']} , "
              f"{mp['fewer_fp_present']}/{mp['n']}")


if __name__ == "__main__":
    main()
