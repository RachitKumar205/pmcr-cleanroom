"""XP02 pilot (exploratory, zero training): how clean are appearance-only cross-patient matches once filtered?

    python scripts/pilot_mutual.py --raw .../MR --runs ... --fold 0 --arm B00 --device cuda

Same frozen encoder, training-patient pairs and plane pairing as XP01 (scripts/pilot_xpatient.py); no
position enters any cost. Cells are the 32x32 feature sites inside the image-only body mask. With
sim = cosine(A cell, B cell), a matcher returns pairs (i in A, j in B):
  nn          every B cell with its most similar A cell (the XP01 rule)
  ratio       nn pairs whose cosine distance is below 0.9 of the distance to the second most similar A cell
  mutual      pairs that are each other's most similar cell (one-to-one)
  mutual_top  the mutual pairs at or above the median similarity of that plane pair's mutual pairs
Each matcher is also scored with a label veto (`+veto`) that uses the three trained organs only (liver 1,
left kidney 3, spleen 4): a pair is dropped if either cell lies in a trained organ and the other cell does
not lie in the same one. The right kidney (2) never enters the veto; it counts as unlabelled there.
Labels are otherwise used for scoring only. For "organ o in A" (>= 4 cells of o in A's plane), the
pseudo-mask on B is the set of B cells paired with an A cell of o. Pooled over plane pairs:
  both-present pairs (B holds >= 4 cells of o): tp, pm (pseudo-mask cells), nb (B's cells of o), and the
      per-plane-pair Dice sum with its count
  absent pairs (B holds no cell of o): pseudo-mask cells and count
  all pairs with na >= 4: pm_all and tp_all (precision including planes where B lacks o)
and, per matcher, the share of B's body cells that received a pair. Writes readouts/XP02-<arm>/summary.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.data.folds import ep2_fold  # noqa: E402
from cleanroom.data.raw import list_patients  # noqa: E402
from pilot_xpatient import MIN_CELLS, N_PAIRS, ORGANS, prepare  # noqa: E402
from readout_crr import build, ckpt_path  # noqa: E402

SEEN = (1, 3, 4)
RATIO = 0.9
MATCHERS = ("nn", "ratio", "mutual", "mutual_top")


def match(sim):
    """sim: n_a x n_b cosines. Returns {matcher: (i, j) index tensors}."""
    nb = sim.shape[1]
    j_all = torch.arange(nb, device=sim.device)
    top2 = sim.topk(min(2, sim.shape[0]), dim=0)
    i_nn = top2.indices[0]
    out = {"nn": (i_nn, j_all)}
    d1 = 1.0 - top2.values[0]
    d2 = 1.0 - top2.values[-1]
    keep = d1 < RATIO * d2
    out["ratio"] = (i_nn[keep], j_all[keep])
    back = sim.argmax(1)                                  # best B cell of each A cell
    mut = back[i_nn] == j_all
    mi, mj = i_nn[mut], j_all[mut]
    out["mutual"] = (mi, mj)
    if len(mi):
        s = sim[mi, mj]
        top = s >= s.median()
        out["mutual_top"] = (mi[top], mj[top])
    else:
        out["mutual_top"] = (mi, mj)
    return out


def veto(i, j, ca, cb):
    a, b = ca[i], cb[j]
    seen_a = torch.isin(a, torch.tensor(SEEN, device=a.device))
    seen_b = torch.isin(b, torch.tensor(SEEN, device=b.device))
    ok = ~((seen_a | seen_b) & (a != b))
    return i[ok], j[ok]


def score(i, j, ca, cb, acc, key):
    g = acc.setdefault(f"{key}|all", {"paired_b": 0, "cells_b": 0, "pairs": 0, "plane_pairs": 0})
    g["paired_b"] += int(torch.unique(j).numel())
    g["cells_b"] += int(len(cb))
    g["pairs"] += int(len(i))
    g["plane_pairs"] += 1
    for o in ORGANS:
        na, nb = int((ca == o).sum()), int((cb == o).sum())
        if na < MIN_CELLS:
            continue
        a = acc.setdefault(f"{key}|{o}", {"tp": 0, "pm": 0, "nb": 0, "dice": 0.0, "n_both": 0,
                                          "absent_cells": 0, "n_absent": 0, "tp_all": 0, "pm_all": 0})
        sel = ca[i] == o
        pm = torch.zeros(len(cb), dtype=torch.bool, device=cb.device)
        pm[j[sel]] = True
        tp = int((pm & (cb == o)).sum())
        a["tp_all"] += tp
        a["pm_all"] += int(pm.sum())
        if nb >= MIN_CELLS:
            a["tp"] += tp
            a["pm"] += int(pm.sum())
            a["nb"] += nb
            a["dice"] += 2 * tp / max(1, int(pm.sum()) + nb)
            a["n_both"] += 1
        elif nb == 0:
            a["absent_cells"] += int(pm.sum())
            a["n_absent"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", default="B00")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rec = arm_registry.resolve(a.arm)
    state = torch.load(ckpt_path(a.runs, a.fold, a.arm), map_location="cpu", weights_only=False)
    dev = torch.device(a.device)
    model = build(rec, state["model"], state.get("head")).to(dev).eval()
    fd = ep2_fold(list_patients(a.raw), a.fold)
    with torch.no_grad():
        P = {pid: prepare(model, a.raw, pid, dev) for pid in fd["train"]}
    rng = np.random.default_rng(np.random.SeedSequence(2024, spawn_key=(a.fold, 9001)))
    allp = [(x, y) for x in fd["train"] for y in fd["train"] if x != y]
    pairs = [allp[i] for i in rng.choice(len(allp), size=min(N_PAIRS, len(allp)), replace=False)]

    acc = {}
    for pa, pb in pairs:
        A, B = P[pa], P[pb]
        za_n, zb_n = A["f"].shape[0], B["f"].shape[0]
        for za in range(0, za_n, 2):
            zb = int(round(za / max(1, za_n - 1) * (zb_n - 1)))
            ma, mb = A["body"][za], B["body"][zb]
            if int(ma.sum()) < 16 or int(mb.sum()) < 16:
                continue
            sim = A["f"][za][ma] @ B["f"][zb][mb].t()
            ca, cb = A["cls"][za][ma], B["cls"][zb][mb]
            for key, (i, j) in match(sim).items():
                score(i, j, ca, cb, acc, key)
                score(*veto(i, j, ca, cb), ca, cb, acc, key + "+veto")

    odir = os.path.join(a.runs, f"fold{a.fold}", "readouts", f"XP02-{a.arm}")
    os.makedirs(odir, exist_ok=True)
    json.dump({"arm": a.arm, "fold": a.fold, "pairs": [list(map(int, p)) for p in pairs], "ratio": RATIO, "acc": acc},
              open(os.path.join(odir, "summary.json"), "w"), indent=1)
    names = {1: "liver", 2: "rkidney", 3: "lkidney", 4: "spleen"}
    for key in [m + s for m in MATCHERS for s in ("", "+veto")]:
        g = acc[f"{key}|all"]
        line = f"fold {a.fold} {key:16s} paired {g['paired_b'] / g['cells_b']:.2f}"
        for o in ORGANS:
            v = acc.get(f"{key}|{o}")
            if v and v["n_both"]:
                line += (f" | {names[o]} prec {v['tp'] / max(1, v['pm']):.2f} rec {v['tp'] / v['nb']:.2f} "
                         f"precall {v['tp_all'] / max(1, v['pm_all']):.2f}")
        print(line)


if __name__ == "__main__":
    main()
