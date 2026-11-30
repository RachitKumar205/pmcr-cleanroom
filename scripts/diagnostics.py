"""Frozen non-EP2 diagnostic readouts (spec §3 PM02/PM03/PM12, §5 G11) on development episodes.

    python scripts/diagnostics.py --cache /work/data/clean/cache-v2 --runs /work/data/clean/runs --fold 0 \
        --arm PM12-s500 [--episodes 64] [--device cuda]

Loads the frozen parent's 15k checkpoint (runs/foldF/<parent>/step15000.pth: encoder, head, aux modules),
puts the whole model in eval mode (frozen BN running statistics, no dropout) and evaluates the declared
diagnostic, under torch.no_grad, on the development episodes: the first N continuation episodes
(ids BASE_UPDATES .. BASE_UPDATES+N-1) of the fold's frozen manifest, materialized with their frozen
augmentation. These episodes are part of the training lineage (every arm consumes them after the fork),
so the output is labeled `"exposure": "training-lineage, exposed"` (spec §1: development diagnostics use
non-query development data or exposed training-lineage slices). No EP2 query volume, label or outcome is
read. No update is made; the model state dict is compared tensor-for-tensor before/after (mutation is an
error) and the torch RNG state is restored. Output: runs/foldF/readouts/<ID>/diagnostic.json with
per-episode values, failures (never skipped silently), summaries and the arm record/digest.

Features: unrefined encoder outputs (D x 32 x 32) of support and query, encoded per image in eval mode.

Hard cells: a 32x32 site is FG when its 8x8 occupancy of the episode mask is > .5, otherwise BG.

Definitions
* PM12 (parent P02 / P02-s500). Per episode run the parent's PCMModule (eval, no_grad, step = episode id)
  to get W_hat = M * W and the true reference R (detached), then `models.pcm.flat_reference_probe` with
  the parent's reduction: loss vs R, vs R rolled by one column, mean over all k-1 non-identity cyclic
  column shifts, and vs the constant matrix with ||R||_F. Scores only; no learning claim. An episode on
  which the parent PCM raises (e.g. the 50-sweep Sinkhorn residual gate) is recorded as a failure.
* PM02-scoring (parent PM02-K16 / -s500). X_s = PCM-selector support rows (parent selector), X_q = all
  1024 query rows. For K in (8, 16, 32), k = min(K, N_s, 1024): `models.pcm.affinity_scoring` on the raw
  rows (PCM's A = X_q X_s^T: relative error of the rank-k paired truncation and of the support-only
  projection, retained energy sum_{j<=k} s_j^2 / sum s_j^2), realized numerical rank / effective rank of
  A (`paired_svd` info), and *scoring*: on the cosine affinity C = unit(X_q) unit(X_s)^T (PM14
  convention) the query FG score of a site is max_i C_pi for raw C, its full-rank SVD reconstruction and
  the rank-k truncation; reported as the AUC (hard query FG vs BG sites, ties 1/2) and the mean FG-minus-
  BG score gap.
* PM03-support_only (parent P02 / -s500). Same rows; V_s = top-k right singular vectors of the
  uncentered X_s, k = min(parent K, N_s); compares X_q V_s V_s^T X_s^T against raw A and the paired rank-k
  truncation (relative Frobenius errors via `affinity_scoring`, plus ||A_so - A_k|| / ||A||), and the same
  cosine scoring AUC/gap for raw, paired-truncated and support-only reconstructions at that k.
  Diagnostic scores only; not paired PCM or its target.
* Strata for PM02/PM03 (declared, from each development episode's own support/query masks only):
    ssl           episode type ssl (supervoxel pseudo-mask)
    recurring_fg  labeled, >= RECUR_MIN hard FG cells in both support and query      (favorable)
    coherent_bg   hard BG of support and of query each one 4-connected component     (favorable)
    favorable     recurring_fg and coherent_bg
    rare_fg       labeled, < RARE_MAX hard query FG cells                            (adversarial)
* G11 (parent B00). Labeled development episodes only. Recipient = the episode's query; donor 1 = its
  own support; donor 2 = the support of the next labeled development episode in id order (cyclic) with
  the same target whose support patient differs from both donor 1's and the query's patient (none: the
  episode is recorded under `no_second_donor`). Banks are the parent's eval ALP banks (window
  eval.window, projection alp.mask; FG local + global, BG local; unit rows) of each donor. Per class with
  n = |donor-1 bank|: single = compose_bank([donor1], [n]); two-donor = compose_bank([donor1, donor2],
  [n - c2, c2]), c2 = min(n // 2, |donor-2 bank|). Same query, same total anchor count and class. Seeded
  per episode by SeedSequence(2024, spawn_key=(fold, G11_TAG, episode id)). Scores: ALP class logits
  (sum_a softmax(20 cos) 20 cos) on the 32x32 grid, margin = FG - BG logit; FG / BG mean margin on hard
  query cells, AUC of margin FG vs BG, per class bank: anchors that never win (argmax cos over all 1024
  query sites), fraction of anchors used, and in the two-donor bank the share of wins taken by donor-2
  anchors. Deltas two - single. Mode strata from development supports only: (target, donor-1 support
  size class), size "large" when its hard FG cell count >= the median over all labeled development
  supports, else "small"; plus whether donor 2 has the same size class. The spec's prevalence-shift and
  missing-mode stresses are not implemented here (no prespecified anatomy modes exist); see `definition`.
"""
import argparse
import json
import math
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.data import manifest as mf  # noqa: E402
from cleanroom.models import alp  # noqa: E402
from cleanroom.models import geometry as geo  # noqa: E402
from cleanroom.models import pcm as M  # noqa: E402
from cleanroom.models.arm_model import three  # noqa: E402
from cleanroom.train import loop  # noqa: E402

EXPOSURE = "training-lineage, exposed"
PM02_KS = (8, 16, 32)
RECUR_MIN = 64          # hard FG cells (of 1024) in support and query for recurring_fg
RARE_MAX = 16           # hard query FG cells below this -> rare_fg
G11_TAG = 1011          # spawn-key purpose tag for the G11 composition draws (outside manifest.PURPOSE)
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

DEFINITIONS = {
    "pm12": "PM12 flat reference probe: parent PCMModule (eval, no_grad, step=episode id) gives W_hat=M*W and the "
            "true detached R; scores = parent-reduction loss of W_hat vs R, vs R rolled +1 column, mean over all "
            "non-identity cyclic column shifts, and vs a constant matrix with ||R||_F (models.pcm."
            "flat_reference_probe). Scores only, no learning claim.",
    "pm02": f"PM02 frozen scoring: X_s = parent PCM-selector support rows, X_q = all query rows; for K in {PM02_KS}, "
            "k=min(K,N_s): models.pcm.affinity_scoring on raw rows (rank-k paired truncation error, support-only "
            "error, retained energy), realized rank/effective rank of A=X_q X_s^T, and cosine-affinity scoring "
            "(FG score = max over support rows) for raw, full-rank SVD reconstruction and rank-k truncation: AUC "
            "hard query FG (occupancy>.5) vs BG sites, ties 1/2, and mean FG-BG score gap. Diagnostics, not a "
            "training gain.",
    "pm03": "PM03 support-only scoring: V_s = top-k right singular vectors of uncentered X_s, k=min(parent K,N_s); "
            "X_q V_s V_s^T X_s^T vs raw A and paired rank-k truncation (relative Frobenius errors, "
            "||A_so-A_k||/||A||) and cosine scoring AUC/gap of raw, truncated and support-only at matched k. "
            "Diagnostic scores only; not paired PCM or its target.",
    "g11": "G11 support composition (closest declared version): labeled development episodes; recipient query = "
           "episode query; donor1 = its support; donor2 = support of the next labeled development episode (id "
           "order, cyclic) with the same target and a support patient different from donor1's and the query's. "
           "Parent eval ALP banks (eval.window, alp.mask) per donor, unit rows. Per class n=|donor1 bank|: "
           "single = compose_bank([d1],[n]); two-donor = compose_bank([d1,d2],[n-c2,c2]), c2=min(n//2,|d2 bank|): "
           "same query, total anchor count and class preserved. ALP logits on the 32x32 grid, margin FG-BG; FG/BG "
           "mean margin on hard query cells, AUC of margin FG vs BG, anchors never winning (argmax cos over all "
           "1024 query sites) per class bank, donor-2 win share. Mode strata from development supports only: "
           "(target, donor1 hard-FG size class vs the median over labeled development supports). Prevalence-"
           "shift and missing-mode stresses are NOT implemented (no prespecified anatomy modes); not the 1-shot "
           "endpoint, no proof of anatomy modes.",
}
STRATA_RULE = {
    "hard_cells": "32x32 site FG when 8x8 occupancy of the episode mask > .5, else BG",
    "ssl": "episode type ssl",
    "recurring_fg": f"labeled and >= {RECUR_MIN} hard FG cells in both support and query (favorable)",
    "coherent_bg": "hard BG of the support and of the query each form exactly one 4-connected component (favorable)",
    "favorable": "recurring_fg and coherent_bg",
    "rare_fg": f"labeled and < {RARE_MAX} hard query FG cells (adversarial)",
}


def kind_of(arm_id):
    base = arm_id[:-5] if arm_id.endswith("-s500") else arm_id
    return {"PM12": "pm12", "PM02-scoring": "pm02", "PM03-support_only": "pm03", "G11": "g11"}.get(base)


# ---------------------------------------------------------------------------------------------- helpers
def auc(pos, neg):
    """P(pos > neg) + .5 P(tie); None when either side is empty."""
    pos, neg = torch.as_tensor(pos).double().reshape(-1), torch.as_tensor(neg).double().reshape(-1)
    if pos.numel() == 0 or neg.numel() == 0:
        return None
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).double() + 0.5 * (d == 0).double()).mean())


def n_components(cells):
    """Number of 4-connected components of a square bool grid (numpy)."""
    cells = np.asarray(cells, bool)
    seen = np.zeros_like(cells)
    n, g = 0, cells.shape[0]
    for r0, c0 in zip(*np.nonzero(cells)):
        if seen[r0, c0]:
            continue
        n += 1
        stack = [(r0, c0)]
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < g and 0 <= cc < g and cells[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
    return n


def strata(ep, s_mask, q_mask):
    hs, hq = geo.hard_fg(s_mask.cpu()), geo.hard_fg(q_mask.cpu())
    ns, nq = int(hs.sum()), int(hq.sum())
    g = geo.GRID
    coherent = (n_components(~hs.reshape(g, g).numpy()) == 1 and n_components(~hq.reshape(g, g).numpy()) == 1)
    lab = ep["type"] == "labeled"
    rec = lab and ns >= RECUR_MIN and nq >= RECUR_MIN
    return {"support_fg_cells": ns, "query_fg_cells": nq,
            "flags": {"ssl": not lab, "recurring_fg": rec, "coherent_bg": coherent,
                      "favorable": rec and coherent, "rare_fg": lab and nq < RARE_MAX}}


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def describe(vals):
    v = [float(x) for x in vals if _finite(x)]
    out = {"n": len(v), "n_missing_or_nonfinite": len(vals) - len(v)}
    if v:
        a = np.asarray(v)
        out.update({"mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()),
                    "max": float(a.max()), "quantiles": {str(q): float(np.quantile(a, q)) for q in QUANTILES}})
    return out


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif _finite(v):
            out[key] = v
    return out


def summarize(records, group_key=None):
    """Summaries of every finite scalar in records[i]['values'], overall and per stratum flag / group."""
    def block(rs):
        keys = sorted({k for r in rs for k in flatten(r["values"])})
        return {k: describe([flatten(r["values"]).get(k) for r in rs]) for k in keys}
    out = {"all": block(records)}
    if group_key == "flags":
        names = sorted({f for r in records for f in r["strata"]["flags"]})
        out["strata"] = {f: block([r for r in records if r["strata"]["flags"][f]]) for f in names}
    elif group_key:
        names = sorted({r[group_key] for r in records})
        out[group_key] = {n: block([r for r in records if r[group_key] == n]) for n in names}
    return out


# ---------------------------------------------------------------------------------------------- loading
def ckpt_path(runs, fold, arm_id):
    return os.path.join(runs, f"fold{fold}", arm_id, f"step{loop.BASE_UPDATES + loop.CONT_UPDATES:05d}.pth")


def load_frozen(t, rec, runs):
    parent = arm_registry.resolve(rec["parent"])
    path = ckpt_path(runs, t.fold, parent["id"])
    ck = t.load(path)
    want = loop.BASE_UPDATES + loop.CONT_UPDATES
    if ck["step"] != want:
        raise RuntimeError(f"{path}: step {ck['step']}, expected {want}")
    model = t.build_arm_model(parent, ck["model"])
    if model.head is not None:
        if ck.get("head") is None:
            raise RuntimeError(f"{path}: parent has a head but the checkpoint has none")
        model.head.load_state_dict(ck["head"])
    if len(model.aux_modules):
        if not ck.get("aux_modules"):
            raise RuntimeError(f"{path}: parent has aux modules but the checkpoint has none")
        model.aux_modules.load_state_dict(ck["aux_modules"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, parent, ck, path


def dev_episodes(t, n):
    eps = t.eps[loop.BASE_UPDATES:loop.BASE_UPDATES + n]
    if len(eps) != n:
        raise RuntimeError(f"manifest has {len(eps)} continuation episodes, {n} requested")
    for i, ep in enumerate(eps):
        if ep["id"] != loop.BASE_UPDATES + i:
            raise RuntimeError(f"episode cursor mismatch at {loop.BASE_UPDATES + i}")
    return eps


@torch.no_grad()
def encode(model, t, ep):
    views = mf.materialize(ep, t.preps, t.regions)
    (s_img, s_mask), (q_img, q_mask) = views["support"], views["query"]
    dev = next(model.encoder.parameters()).device
    f = model.encoder(torch.stack([three(s_img), three(q_img)]).to(dev))
    return {"fs": f[0], "fq": f[1], "s_mask": s_mask.to(dev), "q_mask": q_mask.to(dev)}


def _rows(feat):
    return feat.reshape(feat.shape[0], -1).t()


# ---------------------------------------------------------------------------------------------- PM12
def pm12_episode(model, ep, e):
    mod = model.aux_modules["pcm"]
    _, tel, parts = mod(e["fs"], e["fq"], e["s_mask"], e["q_mask"], step=ep["id"], return_parts=True)
    R = parts["R_true"].detach()
    pr = M.flat_reference_probe(parts["W_hat"].detach(), R, mod.p["reduction"])
    return {"scores": pr, "k": tel["pcm_k"], "Ns": tel["pcm_Ns"], "R_norm": float(R.norm()),
            "W_hat_norm": float(parts["W_hat"].norm()),
            "true_minus_flat": pr["true"] - pr["flat"],
            "true_minus_shift_mean": (pr["true"] - pr["shift_mean"]) if pr["shift_mean"] is not None else None}


# ---------------------------------------------------------------------------------------------- PM02 / PM03
def _support_rows(model_or_params, e):
    p = model_or_params
    sel, _ = M.select_support(e["s_mask"], p["selector"], e["fs"].shape[-1])
    return _rows(e["fs"])[sel], _rows(e["fq"])


def _score(C, hq):
    s = C.max(1).values
    fg, bg = s[hq], s[~hq]
    gap = float(fg.mean() - bg.mean()) if fg.numel() and bg.numel() else None
    return {"auc": auc(fg, bg), "gap": gap}


def _cos_recons(X_s, X_q, k):
    us, uq = M._unit(X_s), M._unit(X_q)
    C = uq @ us.t()
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    Vs = torch.linalg.svd(us, full_matrices=False)[2][:k].t()
    return {"raw": C, "full": (U * S) @ Vh, "truncated": (U[:, :k] * S[:k]) @ Vh[:k],
            "support_only": uq @ Vs @ Vs.t() @ us.t()}


def pm02_episode(params, e, ks=PM02_KS):
    X_s, X_q = _support_rows(params, e)
    hq = geo.hard_fg(e["q_mask"])
    A = X_q @ X_s.t()
    _, _, _, info = M.paired_svd(A, min(max(ks), X_s.shape[0], X_q.shape[0]))
    out = {"Ns": int(X_s.shape[0]), "rank_A": info["rank"], "eff_rank_A": info["eff_rank"], "by_K": {}}
    for K in ks:
        k = min(K, X_s.shape[0], X_q.shape[0])
        sc = M.affinity_scoring(X_s, X_q, k)
        rc = _cos_recons(X_s, X_q, k)
        out["by_K"][f"K{K}"] = {
            "k": k, "rank_capped": int(k < K), "realized_rank": min(k, info["rank"]),
            "retained_energy": sc["energy_k"], "err_truncated": sc["err_truncated"],
            "err_support_only": sc["err_support_only"],
            "err_full": float((A - _full(A)).norm() / A.norm().clamp_min(1e-30)),
            "scoring": {n: _score(rc[n], hq) for n in ("raw", "full", "truncated")}}
    return out


def _full(A):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return (U * S) @ Vh


def pm03_episode(params, e):
    X_s, X_q = _support_rows(params, e)
    hq = geo.hard_fg(e["q_mask"])
    k = min(int(params["K"]), X_s.shape[0], X_q.shape[0])
    A = X_q @ X_s.t()
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    Ak = (U[:, :k] * S[:k]) @ Vh[:k]
    Vs = torch.linalg.svd(X_s, full_matrices=False)[2][:k].t()
    Aso = X_q @ Vs @ Vs.t() @ X_s.t()
    sc = M.affinity_scoring(X_s, X_q, k)
    rc = _cos_recons(X_s, X_q, k)
    n = A.norm().clamp_min(1e-30)
    return {"Ns": int(X_s.shape[0]), "k": k, "rank_capped": int(k < int(params["K"])),
            "retained_energy": sc["energy_k"], "err_truncated": sc["err_truncated"],
            "err_support_only": sc["err_support_only"],
            "err_support_only_minus_truncated": sc["err_support_only"] - sc["err_truncated"],
            "dist_support_only_to_truncated": float((Aso - Ak).norm() / n),
            "scoring": {m: _score(rc[m], hq) for m in ("raw", "truncated", "support_only")}}


# ---------------------------------------------------------------------------------------------- G11
def _bank_scores(q, fg_bank, bg_bank, hq, d2_fg=None, d2_bg=None):
    lf, lb = alp.class_logit(q, fg_bank), alp.class_logit(q, bg_bank)
    m = lf - lb
    fg, bg = m[hq], m[~hq]
    out = {"fg_margin_mean": float(fg.mean()) if fg.numel() else None,
           "bg_margin_mean": float(bg.mean()) if bg.numel() else None,
           "auc_margin": auc(fg, bg), "n_fg_anchors": int(fg_bank.shape[0]), "n_bg_anchors": int(bg_bank.shape[0])}
    uq = geo.unit(q)
    for name, bank, d2 in (("fg", fg_bank, d2_fg), ("bg", bg_bank, d2_bg)):
        win = (uq @ bank.t()).argmax(1)
        used = torch.bincount(win, minlength=bank.shape[0]) > 0
        out[f"{name}_never_win"] = int((~used).sum())
        out[f"{name}_used_frac"] = float(used.float().mean())
        if d2 is not None:
            out[f"{name}_donor2_win_share"] = float((win >= bank.shape[0] - d2).float().mean())
            out[f"{name}_donor2_anchors"] = int(d2)
    return out


def g11_partner(eps, i):
    ep = eps[i]
    taken = {ep["support"]["pid"], ep["query"]["pid"]}
    for j in list(range(i + 1, len(eps))) + list(range(0, i)):
        o = eps[j]
        if o["type"] == "labeled" and o["target"] == ep["target"] and o["support"]["pid"] not in taken:
            return j
    return None


def g11_episode(sw, fold, ep, e, donor2):
    window, mode = int(sw["eval.window"]), sw["alp.mask"]
    fg1, bg1 = geo.alp_banks(e["fs"], e["s_mask"], mode, window)
    fg2, bg2 = geo.alp_banks(donor2["fs"], donor2["s_mask"], mode, window)
    rng = np.random.default_rng(np.random.SeedSequence(mf.DESIGN_SEED, spawn_key=(fold, G11_TAG, int(ep["id"]))))
    banks = {}
    for name, b1, b2 in (("fg", fg1, fg2), ("bg", bg1, bg2)):
        n = int(b1.shape[0])
        c2 = min(n // 2, int(b2.shape[0]))
        banks[name] = {"single": geo.compose_bank([b1], [n], rng), "two": geo.compose_bank([b1, b2], [n - c2, c2], rng),
                       "c2": c2}
    q = _rows(e["fq"])
    hq = geo.hard_fg(e["q_mask"])
    single = _bank_scores(q, banks["fg"]["single"], banks["bg"]["single"], hq)
    two = _bank_scores(q, banks["fg"]["two"], banks["bg"]["two"], hq, banks["fg"]["c2"], banks["bg"]["c2"])
    delta = {k: two[k] - single[k] for k in ("fg_margin_mean", "bg_margin_mean", "auc_margin", "fg_never_win",
                                            "bg_never_win", "fg_used_frac", "bg_used_frac")
             if _finite(two[k]) and _finite(single[k])}
    return {"single": single, "two_donor": two, "delta_two_minus_single": delta}


# ---------------------------------------------------------------------------------------------- driver
def _fail(ep, e):
    return {"episode": ep["id"], "type": ep["type"], "error": f"{type(e).__name__}: {e}",
            "where": traceback.format_exc(limit=3).splitlines()[-3:]}


@torch.no_grad()

def _nan_to_none(x):
    """JSON-safe copy of a nested result: non-finite floats become None; returns (copy, count)."""
    if isinstance(x, float):
        return (x, 0) if np.isfinite(x) else (None, 1)
    if isinstance(x, dict):
        n, out = 0, {}
        for k, v in x.items():
            out[k], c = _nan_to_none(v)
            n += c
        return out, n
    if isinstance(x, (list, tuple)):
        n, out = 0, []
        for v in x:
            v, c = _nan_to_none(v)
            out.append(v)
            n += c
        return out, n
    return x, 0

def run(t, arm_id, runs, n_episodes):
    rec = arm_registry.resolve(arm_id)
    kind = kind_of(arm_id)
    if rec["kind"] != "frozen" or kind is None:
        raise SystemExit(f"{arm_id}: not a frozen diagnostic handled here (kind {rec['kind']})")
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    model, parent, ck, path = load_frozen(t, rec, runs)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    eps = dev_episodes(t, n_episodes)
    pcm_params = None
    if kind in ("pm12", "pm02", "pm03"):
        terms = [x for x in parent["switches"]["aux"] if x["name"] == "pcm"]
        if len(terms) != 1:
            raise RuntimeError(f"{parent['id']}: expected one PCM term")
        pcm_params = M.full_params(terms[0]["params"])
        if kind == "pm12" and model.aux_modules["pcm"].p != pcm_params:
            raise RuntimeError("PCM module parameters differ from the parent's aux parameters")
    enc = {}
    records, failures, extra = [], [], {}
    for ep in eps:
        try:
            enc[ep["id"]] = encode(model, t, ep)
        except Exception as ex:     # recorded, never skipped silently
            failures.append(_fail(ep, ex))
    if kind == "g11":
        lab = [ep for ep in eps if ep["type"] == "labeled"]
        sizes = [int(geo.hard_fg(enc[ep["id"]]["s_mask"].cpu()).sum()) for ep in lab if ep["id"] in enc]
        med = float(np.median(sizes)) if sizes else None
        extra["mode_strata_rule"] = {"support_size_median_hard_fg_cells": med,
                                     "rule": "(target, 'large' if donor-1 support hard FG cells >= median over "
                                             "labeled development supports else 'small')"}
        extra["no_second_donor"] = []
        for i, ep in enumerate(lab):
            if ep["id"] not in enc:
                continue
            j = g11_partner(lab, i)
            if j is None or lab[j]["id"] not in enc:
                extra["no_second_donor"].append(ep["id"])
                continue
            e, d2 = enc[ep["id"]], enc[lab[j]["id"]]
            try:
                vals = g11_episode(parent["switches"], t.fold, ep, e, d2)
            except Exception as ex:
                failures.append(_fail(ep, ex))
                continue
            n1 = int(geo.hard_fg(e["s_mask"].cpu()).sum())
            n2 = int(geo.hard_fg(d2["s_mask"].cpu()).sum())
            c1, c2 = ("large" if n1 >= med else "small"), ("large" if n2 >= med else "small")
            records.append({"episode": ep["id"], "type": ep["type"], "target": ep["target"],
                            "donor1": dict(ep["support"]), "donor2": dict(lab[j]["support"]),
                            "donor2_episode": lab[j]["id"], "query": dict(ep["query"]),
                            "mode_stratum": f"t{ep['target']}-{c1}", "donor2_same_size_class": c1 == c2,
                            "values": vals})
        summary = summarize(records, "mode_stratum")
    else:
        for ep in eps:
            if ep["id"] not in enc:
                continue
            e = enc[ep["id"]]
            try:
                if kind == "pm12":
                    vals = pm12_episode(model, ep, e)
                elif kind == "pm02":
                    vals = pm02_episode(pcm_params, e)
                else:
                    vals = pm03_episode(pcm_params, e)
            except Exception as ex:
                failures.append(_fail(ep, ex))
                continue
            r = {"episode": ep["id"], "type": ep["type"], "target": ep.get("target"), "values": vals}
            if kind in ("pm02", "pm03"):
                r["strata"] = strata(ep, e["s_mask"], e["q_mask"])
            records.append(r)
        summary = summarize(records, "flags" if kind in ("pm02", "pm03") else None)
    after = model.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    if changed or set(before) != set(after):
        raise RuntimeError(f"frozen diagnostic mutated model state: {changed[:5]}")
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state_all(rng_cuda)
    out = {"arm": rec, "arm_digest": arm_registry.digest(rec), "parent": parent["id"],
           "parent_digest": arm_registry.digest(parent), "checkpoint": path, "step": ck["step"],
           "checkpoint_arm_digest": ck.get("arm_digest"),
           "parent_digest_match": ck.get("arm_digest") == arm_registry.digest(parent),
           "binding": ck.get("binding"), "fold": t.fold, "exposure": EXPOSURE,
           "development_episodes": {"first_id": eps[0]["id"], "last_id": eps[-1]["id"], "n": len(eps),
                                    "source": "first continuation episodes of the fold's frozen manifest",
                                    "n_labeled": sum(ep["type"] == "labeled" for ep in eps)},
           "model_mode": "eval (frozen BN running statistics), no_grad, unrefined encoder features",
           "state_unchanged": True, "definition": DEFINITIONS[kind], "n_records": len(records),
           "failures": failures, "summary": summary, "episodes": records, **extra}
    if kind in ("pm02", "pm03"):
        out["strata_rule"] = STRATA_RULE
    if kind == "pm02":
        out["Ks"] = list(PM02_KS)
    out, n_nan = _nan_to_none(out)
    out["non_finite_values"] = n_nan          # NaN/inf stored as null and counted, never dropped silently
    odir = os.path.join(runs, f"fold{t.fold}", "readouts", arm_id)
    os.makedirs(odir, exist_ok=True)
    opath = os.path.join(odir, "diagnostic.json")
    with open(opath + ".tmp", "w") as f:
        json.dump(out, f, indent=1, default=str, allow_nan=False)
    os.replace(opath + ".tmp", opath)
    return out, opath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from run import trainer
    rec = arm_registry.resolve(a.arm)
    if rec["kind"] != "frozen" or kind_of(a.arm) is None:
        raise SystemExit(f"{a.arm}: not a frozen diagnostic handled here")
    psw = arm_registry.resolve(rec["parent"])["switches"]
    torch.backends.cudnn.benchmark = False
    t = trainer(a, psw["stream"], psw["alp.mask"])
    out, opath = run(t, a.arm, a.runs, a.episodes)
    if not out["parent_digest_match"]:
        print(f"WARNING: checkpoint arm digest differs from the current {out['parent']} record", flush=True)
    print(f"{a.arm} fold {a.fold}: {out['n_records']} records, {len(out['failures'])} failures -> {opath}")


if __name__ == "__main__":
    main()
