"""CAL01 analysis (spec/cal01-dev-calibration.md).

    python scripts/cal01_analysis.py --runs results/runs --arms B00 C01 C02 --out results/cal01.json

Step 1 locks one threshold per (model, fold) from development histograms only (mean seen-organ volume Dice
over candidate edges in [-5, 5]; ties to the edge closest to 0) and writes them before any query is
scored. Step 2 applies the locked thresholds to the FP01 query histograms of the same model and fold, after
checking that the CAL01 query counts at 0 equal the FP01 rows. Step 3 reports right-kidney false positives
inside the other labelled organs.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom.eval import fp01  # noqa: E402
from fp01_analysis import bootstrap, load  # noqa: E402

UNSEEN, SEEN, FOLDS = 2, (1, 3, 4), (0, 1, 2, 3, 4)
CAND = np.flatnonzero((fp01.EDGES >= -5 - 1e-9) & (fp01.EDGES <= 5 + 1e-9))


def lock(dev):
    """dev: {(pid, organ): {set: hist}} -> (edge index, objective curve)."""
    obj = np.array([np.mean([fp01.at_threshold(hs, j)["dice"] for hs in dev.values()]) for j in CAND])
    best = np.flatnonzero(np.isclose(obj, obj.max(), rtol=0, atol=1e-12))
    j = CAND[best[np.argmin(np.abs(fp01.EDGES[CAND[best]]))]]
    return int(j), obj


def load_dev(runs, arm, f):
    z = np.load(os.path.join(runs, f"fold{f}", "readouts", f"CAL01-{arm}", "dev_hist.npz"))
    out = defaultdict(dict)
    for k in z.files:
        if k == "edges":
            continue
        pid, o, s = k[1:].split("_", 2)
        out[(int(pid), int(o[1:]))][s] = z[k]
    assert all(o in SEEN for _, o in out), "development side must hold seen organs only"
    return dict(out)


def patient_dice(H, organs, jf):
    d = defaultdict(list)
    for (f, q, o), hs in H.items():
        if o in organs:
            d[q].append(fp01.at_threshold(hs, jf[f])["dice"])
    return {q: float(np.mean(v)) for q, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arms", nargs="+", default=["B00", "C01", "C02"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # Step 1: lock thresholds on development data only.
    locked = {}
    for arm in a.arms:
        locked[arm] = {}
        for f in FOLDS:
            j, obj = lock(load_dev(a.runs, arm, f))
            locked[arm][f] = {"edge": j, "threshold": float(fp01.EDGES[j]), "dev_dice": float(obj.max()),
                              "dev_dice_at_0": float(obj[np.flatnonzero(CAND == fp01.ZERO)[0]])}
    json.dump(locked, open(a.out.replace(".json", "_locked.json"), "w"), indent=1)

    # Step 2: consistency check, then score the queries.
    H = {arm: load(a.runs, f"FP01-{arm}", FOLDS) for arm in a.arms}
    for arm in a.arms:
        for f in FOLDS:
            man = json.load(open(os.path.join(a.runs, f"fold{f}", "readouts", f"CAL01-{arm}", "manifest.json")))
            for c in man["query_counts_tau0"]:
                ref = fp01.at_threshold(H[arm][(f, c["query"], c["organ"])])
                if any(c[k] != ref[k] for k in ("tp", "fp", "fn")):
                    raise ValueError(f"CAL01/FP01 mismatch {arm} f{f} q{c['query']} o{c['organ']}")
    zero = {f: fp01.ZERO for f in FOLDS}
    rows, D = {}, {}
    for arm in a.arms:
        for cal, jf in (("0", zero), ("cal", {f: locked[arm][f]["edge"] for f in FOLDS})):
            name = f"{arm}@{cal}"
            c ={"tp": 0, "fn": 0, "fp_absent": 0, "fp_present": 0}
            for (f, q, o), hs in H[arm].items():
                if o == UNSEEN:
                    r = fp01.at_threshold(hs, jf[f])
                    for k in c:
                        c[k] += r[k]
            D[name] = patient_dice(H[arm], {UNSEEN}, jf)
            seen = patient_dice(H[arm], set(SEEN), jf)
            rows[name] = {"unseen_dice": 100 * float(np.mean(list(D[name].values()))),
                          "recall": c["tp"] / (c["tp"] + c["fn"]), "fp_absent": c["fp_absent"],
                          "fp_present": c["fp_present"], "seen_dice": 100 * float(np.mean(list(seen.values()))),
                          "thresholds": [float(fp01.EDGES[jf[f]]) for f in FOLDS]}

    def contrast(x, y):
        qs = sorted(D[x])
        d = [100 * (D[x][q] - D[y][q]) for q in qs]
        m, ci = bootstrap(d)
        fold_of = defaultdict(set)
        for (f, q, o) in H[a.arms[0]]:
            fold_of[q].add(f)
        lofo = []
        for f in FOLDS:
            keep = [100 * (D[x][q] - D[y][q]) for q in qs if f not in fold_of[q]]
            lofo.append(float(np.mean(keep)))
        return {"mean": m, "ci": ci, "wins": sum(v > 0 for v in d), "losses": sum(v < 0 for v in d),
                "n": len(d), "lofo": [min(lofo), max(lofo)]}

    con = {}
    for x, y in (("C02@cal", "B00@cal"), ("C02@0", "B00@0"), ("C01@cal", "B00@cal"), ("C01@0", "B00@0"),
                 ("B00@cal", "B00@0"), ("C02@cal", "C02@0")):
        if x in D and y in D:
            con[f"{x} - {y}"] = contrast(x, y)

    # Step 3: right-kidney false positives inside other labelled organs.
    overlap = {}
    for arm in a.arms:
        for cal, jf in (("0", zero), ("cal", {f: locked[arm][f]["edge"] for f in FOLDS})):
            per = {f: {k: 0 for k in (0, 1, 3, 4)} for f in FOLDS}
            for f in FOLDS:
                z = np.load(os.path.join(a.runs, f"fold{f}", "readouts", f"CAL01-{arm}", "query_lab.npz"))
                for key in z.files:
                    if key.endswith("_edges") or key == "edges" or "_o2_" not in key:
                        continue
                    k = int(key.rsplit("lab", 1)[1])
                    if k != UNSEEN:
                        per[f][k] += fp01.above(z[key], jf[f])
            tot = {k: sum(per[f][k] for f in FOLDS) for k in (0, 1, 3, 4)}
            overlap[f"{arm}@{cal}"] = {"per_fold": per, "total": tot,
                                        "share_in_left_kidney": tot[3] / max(1, sum(tot.values()))}

    json.dump({"locked": locked, "rows": rows, "contrasts": con, "rk_fp_by_label": overlap},
              open(a.out, "w"), indent=1)
    print("locked thresholds (development only):")
    for arm in a.arms:
        print(f"  {arm}: " + ", ".join(f"f{f} {locked[arm][f]['threshold']:+.2f}" for f in FOLDS))
    print(f"\n{'row':10s} {'RK Dice':>8s} {'recall':>7s} {'FP absent':>10s} {'FP present':>10s} {'seen Dice':>9s}")
    for n, r in rows.items():
        print(f"{n:10s} {r['unseen_dice']:8.2f} {r['recall']:7.3f} {r['fp_absent']:10d} {r['fp_present']:10d} "
              f"{r['seen_dice']:9.2f}")
    print()
    for n, c in con.items():
        print(f"{n:22s} {c['mean']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] W/L {c['wins']}/{c['losses']} "
              f"LOFO {c['lofo'][0]:+.2f} to {c['lofo'][1]:+.2f}")
    print()
    for n, o in overlap.items():
        t = o["total"]
        print(f"{n:10s} RK FP in: background {t[0]}, liver {t[1]}, left kidney {t[3]}, spleen {t[4]} "
              f"(left-kidney share {100 * o['share_in_left_kidney']:.3f}%)")


if __name__ == "__main__":
    main()
