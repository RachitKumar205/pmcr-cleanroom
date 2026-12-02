"""XP01 pilot (exploratory, zero training): can a label-free cost propose correct cross-patient matches?

    python scripts/pilot_xpatient.py --raw .../MR --runs ... --fold 0 --arm B00 --device cuda

Frozen 15k encoder of a head-less arm; the fold's training patients only (no EP2 support or query is read).
For seeded ordered patient pairs (A, B) and every second plane z of A, the plane of B at the same relative
index round(z / (Z_A - 1) * (Z_B - 1)) is its partner (no label in the pairing). Cells are the 32x32 feature
sites inside the image-only body mask (occupancy > 0.5). Costs between a cell of A and a cell of B:
  app        1 - cosine of the unit features
  pos        ||r_A - r_B||^2 / 0.15^2, r = cell centre in [0, 1]^2 of the volume's body bounding box
  mix_a      app + a * pos, a in {0.1, 0.3, 1.0}
Two matchings per cost: `ot` = balanced entropic transport with uniform masses (log-domain Sinkhorn,
eps 0.05, 100 sweeps, float64) and `nn` = each B cell takes its cheapest A cell.
Labels (liver 1, right kidney 2, left kidney 3, spleen 4) are used for scoring only:
  same      share of the mass leaving A's cells of organ c that lands on B cells of organ c, on plane pairs
            where both planes hold >= 4 cells of c; `chance` is c's share of B's body cells there
  pmask     pseudo-mask on B for the region "organ c in A": B cells that receive more than half their mass
            from the region (ot) or whose cheapest A cell is in it (nn); Dice against organ c in B where
            both planes hold c, and the mean number of pseudo-mask cells where B holds no c (`absent`)
The right kidney is scored on training patients as a diagnostic of the matching; Setting-2 training never
sees those planes. Writes readouts/XP01-<arm>/summary.json.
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
from cleanroom.data.preprocess import prepare_eval_scan  # noqa: E402
from cleanroom.data.raw import list_patients, read_patient  # noqa: E402
from cleanroom.models.alp import project  # noqa: E402
from pilot_norm import encode, volume_body  # noqa: E402
from readout_crr import build, ckpt_path  # noqa: E402

ORGANS = (1, 2, 3, 4)
SIGMA, EPS, SWEEPS, MIN_CELLS, N_PAIRS = 0.15, 0.05, 100, 4, 30
COSTS = ("app", "pos", "mix_0.1", "mix_0.3", "mix_1.0")


def sinkhorn(cost, eps=EPS, sweeps=SWEEPS):
    """Balanced entropic OT with uniform masses; cost n x m (float64). Returns the plan."""
    n, m = cost.shape
    la = torch.full((n,), -np.log(n), dtype=cost.dtype, device=cost.device)
    lb = torch.full((m,), -np.log(m), dtype=cost.dtype, device=cost.device)
    K = -cost / eps
    f, g = torch.zeros_like(la), torch.zeros_like(lb)
    for _ in range(sweeps):
        f = la - torch.logsumexp(K + g[None], 1)
        g = lb - torch.logsumexp(K + f[:, None], 0)
    return torch.exp(K + f[:, None] + g[None])


def cell_coords(body, grid):
    """Body bounding box of the volume -> (grid*grid) x 2 normalised cell-centre coordinates."""
    ys, xs = np.nonzero(body.any(0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    k = body.shape[-1] // grid
    c = (np.arange(grid) + 0.5) * k
    yy, xx = np.meshgrid((c - y0) / (y1 - y0), (c - x0) / (x1 - x0), indexing="ij")
    return np.stack([yy.reshape(-1), xx.reshape(-1)], 1)


def prepare(model, raw, pid, dev):
    s = prepare_eval_scan(read_patient(raw, pid))
    body = volume_body(s["image"])
    feats = encode(model, s["image"], dev)                                   # Z x D x h x w
    grid = feats.shape[-1]
    f = feats.permute(0, 2, 3, 1).reshape(feats.shape[0], grid * grid, -1)
    f = (f / f.norm(dim=-1, keepdim=True).clamp_min(1e-4)).double()
    lab = torch.from_numpy(s["label"])
    occ = torch.stack([project((lab == o).float(), "occupancy", grid).reshape(lab.shape[0], -1) for o in ORGANS])
    cls = torch.zeros(lab.shape[0], grid * grid, dtype=torch.long)
    best, arg = occ.max(0)
    cls[best > 0.5] = torch.tensor(ORGANS)[arg[best > 0.5]]
    inb = project(torch.from_numpy(body).float(), "occupancy", grid).reshape(lab.shape[0], -1) > 0.5
    return {"f": f, "cls": cls.to(dev), "body": inb.to(dev),
            "r": torch.from_numpy(cell_coords(body, grid)).double().to(dev)}


def score(P, ca, cb, acc, key, kind):
    """P: n x m plan (ot) or one-hot B->A assignment (nn); ca, cb: organ class per cell (0 = other body)."""
    col = P.sum(0).clamp_min(1e-300)
    for o in ORGANS:
        ia, ib = ca == o, cb == o
        na, nb = int(ia.sum()), int(ib.sum())
        if na < MIN_CELLS:
            continue
        a = acc.setdefault(f"{key}|{kind}|{o}", {"same": 0.0, "mass": 0.0, "chance": 0.0, "n_both": 0,
                                                 "dice": 0.0, "absent_cells": 0.0, "n_absent": 0})
        pm = (P[ia].sum(0) / col) > 0.5
        if nb >= MIN_CELLS:
            a["same"] += float(P[ia][:, ib].sum())
            a["mass"] += float(P[ia].sum())
            a["chance"] += nb / len(cb)
            a["n_both"] += 1
            tp = int((pm & ib).sum())
            a["dice"] += 2 * tp / max(1, int(pm.sum()) + nb)
        elif nb == 0:
            a["absent_cells"] += float(pm.sum())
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

    acc, n_planes = {}, 0
    for pa, pb in pairs:
        A, B = P[pa], P[pb]
        za_n, zb_n = A["f"].shape[0], B["f"].shape[0]
        for za in range(0, za_n, 2):
            zb = int(round(za / max(1, za_n - 1) * (zb_n - 1)))
            ma, mb = A["body"][za], B["body"][zb]
            if int(ma.sum()) < 16 or int(mb.sum()) < 16:
                continue
            n_planes += 1
            app = 1.0 - A["f"][za][ma] @ B["f"][zb][mb].t()
            pos = torch.cdist(A["r"][ma], B["r"][mb]).pow(2) / SIGMA ** 2
            ca, cb = A["cls"][za][ma], B["cls"][zb][mb]
            for key in COSTS:
                c = app if key == "app" else pos if key == "pos" else app + float(key.split("_")[1]) * pos
                score(sinkhorn(c), ca, cb, acc, key, "ot")
                nn = torch.zeros_like(c)
                nn[c.argmin(0), torch.arange(c.shape[1], device=c.device)] = 1.0
                score(nn, ca, cb, acc, key, "nn")

    odir = os.path.join(a.runs, f"fold{a.fold}", "readouts", f"XP01-{a.arm}")
    os.makedirs(odir, exist_ok=True)
    json.dump({"arm": a.arm, "fold": a.fold, "pairs": pairs, "plane_pairs": n_planes, "acc": acc},
              open(os.path.join(odir, "summary.json"), "w"), indent=1)
    names = {1: "liver", 2: "rkidney", 3: "lkidney", 4: "spleen"}
    for k, v in sorted(acc.items()):
        key, kind, o = k.split("|")
        if v["n_both"]:
            print(f"fold {a.fold} {key:8s} {kind} {names[int(o)]:8s} same {v['same'] / v['mass']:.3f} "
                  f"chance {v['chance'] / v['n_both']:.3f} dice {v['dice'] / v['n_both']:.3f} "
                  f"absent {v['absent_cells'] / max(1, v['n_absent']):.1f} (n {v['n_both']}/{v['n_absent']})")


if __name__ == "__main__":
    main()
