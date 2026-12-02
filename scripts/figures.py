"""FIG01 / FIG02 (spec/fig01-qualitative.md): qualitative figures, rendered on the training host.

    python scripts/figures.py --raw .../MR --runs ... --out /work/data/clean/figs [--device cuda]

FIG01: saved EP2 predictions (threshold 0) of B00, P02-s500, C05 and C02 on the two query patients whose
patient-mean B00 unseen right-kidney Dice is closest to the median; one kidney slice and one kidney-free
slice each. FIG02: what PCM pairs on one support/query episode, from the B00 and P02-s500 checkpoints.
Only the figure files are written; no voxel data leaves this directory.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.data.folds import ep2_fold  # noqa: E402
from cleanroom.data.preprocess import prepare_eval_scan  # noqa: E402
from cleanroom.data.raw import list_patients, read_patient  # noqa: E402
from cleanroom.eval.ep2 import support_slice  # noqa: E402
from cleanroom.models import pcm as PCM  # noqa: E402
from readout_crr import build, ckpt_path  # noqa: E402

RK, LIVER = 2, 1
ARMS = [("B00", "Baseline (ALP)"), ("P02-s500", "Spectral PCM"), ("C05", "CRR as printed"),
        ("C02", "Static query refinement")]
# Okabe-Ito (colour-blind safe): correct blue, false positive vermillion, missed reddish purple
COL = {"tp": (0.0, 0.447, 0.698), "fp": (0.835, 0.369, 0.0), "fn": (0.8, 0.475, 0.655)}
LIVER_C, RK_C = (0.94, 0.89, 0.26), (0.34, 0.71, 0.91)
BOX = {"fc": "k", "alpha": 0.55, "pad": 1, "ec": "none"}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.4})


def rows(runs, arm, f):
    return json.load(open(os.path.join(runs, f"fold{f}", arm, "ep2", "rows.json")))["rows"]


def pick_patients(runs):
    d, first = defaultdict(list), {}
    for f in range(5):
        for r in rows(runs, "B00", f):
            if r["organ"] == RK:
                d[r["query"]].append(r["dice"])
                first.setdefault(r["query"], f)
    pm = {q: float(np.mean(v)) for q, v in d.items()}
    med = float(np.median(list(pm.values())))
    order = sorted(pm, key=lambda q: (abs(pm[q] - med), q))
    return [(q, first[q], pm[q]) for q in order[:2]], med


def pick_slices(label):
    pos = np.nonzero((label == RK).reshape(label.shape[0], -1).any(1))[0]
    mid = int(pos[len(pos) // 2])
    cands = [z for z in (int(pos.min()) - 1, int(pos.max()) + 1) if 0 <= z < label.shape[0]]
    liver = {z: int((label[z] == LIVER).sum()) for z in cands}
    empty = sorted(cands, key=lambda z: (-liver[z], z))[0]
    return mid, empty


def gray(img):
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def overlay(ax, img, pred, gt, liver, box, label_only=False):
    y0, y1, x0, x1 = box
    rgb = np.repeat(gray(img)[..., None], 3, -1)
    if not label_only:
        for name, m in (("tp", pred & gt), ("fp", pred & ~gt), ("fn", ~pred & gt)):
            rgb[m] = 0.3 * rgb[m] + 0.7 * np.array(COL[name])
    ax.imshow(rgb[y0:y1, x0:x1], interpolation="nearest")
    if liver[y0:y1, x0:x1].any():
        ax.contour(liver[y0:y1, x0:x1], levels=[0.5], colors=[LIVER_C], linewidths=0.6)
    if label_only and gt[y0:y1, x0:x1].any():
        ax.contour(gt[y0:y1, x0:x1], levels=[0.5], colors=[RK_C], linewidths=0.8)
    ax.set_xticks([]), ax.set_yticks([])


def crop_box(lab, zs, pad=16):
    """Bounding box of the liver and right-kidney labels on the patient's shown slices, padded."""
    m = np.zeros(lab.shape[1:], bool)
    for z in zs:
        m |= (lab[z] == RK) | (lab[z] == LIVER)
    ys, xs = np.nonzero(m)
    H, W = m.shape
    return (max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1))


def fig01(a):
    pats, med = pick_patients(a.runs)
    preds = {}
    for arm, _ in ARMS:
        for q, f, _ in pats:
            preds[(arm, q)] = np.load(os.path.join(a.runs, f"fold{f}", arm, "ep2", "predictions.npz"))[f"q{q}_o{RK}"]
    dice = {(arm, q): next(r["dice"] for r in rows(a.runs, arm, f) if r["query"] == q and r["organ"] == RK)
            for arm, _ in ARMS for q, f, _ in pats}
    fig, axes = plt.subplots(4, 1 + len(ARMS), figsize=(7.0, 5.2))
    record = {"median_B00_dice": med, "patients": []}
    r = 0
    for q, f, pmd in pats:
        scan = read_patient(a.raw, q)
        img, lab = scan.image, scan.label
        mid, empty = pick_slices(lab)
        box = crop_box(lab, (mid, empty))
        record["patients"].append({"query": q, "fold": f, "b00_patient_mean_dice": pmd, "kidney_slice": mid,
                                   "kidney_free_slice": empty, "crop": [int(b) for b in box]})
        for z, tag in ((mid, "kidney slice"), (empty, "no kidney")):
            gt, liver = lab[z] == RK, lab[z] == LIVER
            ax = axes[r, 0]
            overlay(ax, img[z], np.zeros_like(gt), gt, liver, box, label_only=True)
            ax.set_ylabel(f"Patient {q}\n{tag}", fontsize=7)
            for c, (arm, title) in enumerate(ARMS, 1):
                p = preds[(arm, q)][z].astype(bool)
                if p.shape != gt.shape:
                    raise ValueError(f"prediction grid {p.shape} != label grid {gt.shape}")
                overlay(axes[r, c], img[z], p, gt, liver, box)
                if z == mid:
                    axes[r, c].text(0.02, 0.97, f"Dice {100 * dice[(arm, q)]:.1f}%", color="w", fontsize=6,
                                    transform=axes[r, c].transAxes, va="top", bbox=BOX)
            r += 1
    axes[0, 0].set_title("Image, label", fontsize=7)
    for c, (_, title) in enumerate(ARMS, 1):
        axes[0, c].set_title(title, fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ("tp", "fp", "fn")]
    handles += [plt.Line2D([0], [0], color=RK_C, lw=1), plt.Line2D([0], [0], color=LIVER_C, lw=1)]
    fig.legend(handles, ["Correct kidney", "False positive", "Missed kidney", "Right kidney (label)",
                         "Liver (label)"], loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.965, bottom=0.05, wspace=0.03, hspace=0.04)
    fig.savefig(os.path.join(a.out, "fig_masks.pdf"))
    return record


def up(x, n=256):
    return F.interpolate(x[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0]


def pcm_parts(arm, a, fold, sup, zs, q, zq, dev):
    state = torch.load(ckpt_path(a.runs, fold, arm), map_location="cpu", weights_only=False)
    model = build(arm_registry.resolve(arm), state["model"], state.get("head")).to(dev).eval()
    mod = PCM.PCMModule(arm_registry.resolve("P02-s500")["switches"]["aux"][0]["params"]).to(dev).eval()
    if arm == "P02-s500":
        mod.load_state_dict({k[len("pcm."):]: v for k, v in state["aux_modules"].items() if k.startswith("pcm.")})
    three = lambda x: x[None].expand(3, *x.shape)  # noqa: E731
    with torch.no_grad():
        fs = model.encoder(three(torch.from_numpy(sup["image"][zs]))[None].to(dev))[0]
        fq = model.encoder(three(torch.from_numpy(q["image"][zq]))[None].to(dev))[0]
        s_mask = torch.from_numpy((sup["label"][zs] == RK).astype(np.float32)).to(dev)
        q_mask = torch.from_numpy((q["label"][zq] == RK).astype(np.float32)).to(dev)
        _, tel, parts = mod(fs, fq, s_mask, q_mask, step=0, return_parts=True)
    return {k: v.detach().float().cpu() for k, v in parts.items() if torch.is_tensor(v)}, tel


def fig02(a, first):
    dev = torch.device(a.device)
    q, fold = first["query"], first["fold"]
    fd = ep2_fold(list_patients(a.raw), fold)
    sup = prepare_eval_scan(read_patient(a.raw, fd["support"]))
    qs = prepare_eval_scan(read_patient(a.raw, q))
    zs, zq = support_slice(sup["label_native"], RK), first["kidney_slice"]
    rk = qs["label"][zq] == RK
    liver = qs["label"][zq] == LIVER
    out = {}
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.95]})
    sel, _ = PCM.select_support(torch.from_numpy((sup["label"][zs] == RK).astype(np.float32)), "occupancy_pos")
    sel = sel.reshape(PCM.GRID, PCM.GRID).numpy()
    cell = sup["image"].shape[-1] // PCM.GRID
    for r, arm in enumerate(("B00", "P02-s500")):
        parts, tel = pcm_parts(arm, a, fold, sup, zs, qs, zq, dev)
        U = parts["U"]
        shares = []
        ax = axes[r, 0]
        if r == 0:
            ax.imshow(gray(sup["image"][zs]), cmap="gray")
            ax.contour(sup["label"][zs] == RK, levels=[0.5], colors=[RK_C], linewidths=0.6)
            for (i, j) in zip(*np.nonzero(sel)):
                ax.add_patch(plt.Rectangle((j * cell - 0.5, i * cell - 0.5), cell, cell, fill=False,
                                           ec=COL["fp"], lw=0.35))
            ax.set_title("Support, selected cells", fontsize=7)
            ax.set_xticks([]), ax.set_yticks([])
        else:
            ax.axis("off")
        axes[r, 1].set_ylabel("Baseline features" if arm == "B00" else "After PCM training", fontsize=7)
        for i in range(3):
            m = up((U[:, i] ** 2).reshape(PCM.GRID, PCM.GRID)).numpy()
            tot = float(m.sum())
            sk, sl = float(m[rk].sum() / tot), float(m[liver].sum() / tot)
            shares.append({"mode": i + 1, "kidney": sk, "liver": sl})
            ax = axes[r, 1 + i]
            ax.imshow(gray(qs["image"][zq]), cmap="gray")
            ax.imshow(m / m.max(), cmap="magma", alpha=0.6)
            ax.contour(rk, levels=[0.5], colors=[RK_C], linewidths=0.6)
            ax.contour(liver, levels=[0.5], colors=[LIVER_C], linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            ax.text(0.02, 0.03, f"kidney {100 * sk:.1f}%  liver {100 * sl:.1f}%", color="w", fontsize=6,
                    transform=ax.transAxes, bbox=BOX)
        R = parts["R"].numpy()
        ax = axes[r, 4]
        ax.imshow(R, cmap="viridis")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel("support prototype", fontsize=6)
        if r == 1:
            ax.set_xlabel("query prototype", fontsize=6)
        off = float(np.abs(R - np.diag(np.diag(R))).max())
        out[arm] = {"modes": shares, "R_offdiag_max_abs": off, "R_diag_mean": float(np.diag(R).mean()),
                    "pcm_k": tel["pcm_k"], "pcm_Ns": tel["pcm_Ns"]}
    axes[0, 4].set_title("Target $\\mathbf{R}$", fontsize=7)
    for i in range(3):
        axes[0, 1 + i].set_title(f"Query, mode {i + 1} ($\\mathbf{{U}}_{i + 1}^2$)", fontsize=7)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.9, bottom=0.06, wspace=0.05, hspace=0.06)
    fig.savefig(os.path.join(a.out, "fig_pcm.pdf"))
    return {"fold": fold, "support": fd["support"], "support_slice": zs, "query": q, "query_slice": zq, **out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = fig01(a)
    rec["fig02"] = fig02(a, rec["patients"][0])
    json.dump(rec, open(os.path.join(a.out, "figures.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
