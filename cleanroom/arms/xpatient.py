"""Cross-patient contrastive matching (exploratory, post hoc; not in the clean-room spec).

Active on labeled episodes only (support and query are different patients). Cells are the 32x32 encoder
sites of each view inside its image-only body mask (cleanroom.data.supervoxel3d.body_mask on the view's own
min-max, occupancy > 0.5). Matching, on detached features: each query cell takes its cheapest support cell
under cost = (1 - cosine) + a * ||r_q - r_s||^2 / 0.15^2, with r the cell centre in the [0, 1]^2 body
bounding box of its own view; a query cell inside the episode's organ mask (occupancy > 0.5) may only match a
support cell inside it, and the same outside. Only the cheapest half of the matched query cells are kept.
Loss: cross-entropy of softmax_s(cos(q, s) / 0.1) over all support body cells against the matched cell, mean
over the kept query cells; gradients reach both views' features.

  X01   a = 0.3
  X01s  X01 with every target rolled by half the support body cells (wrong partner, same loss)
  X02   a = 0 (appearance-only matching)
  X03   X02 with the full label veto: every cell carries an identity, one of the trained organs (liver 1,
        left kidney 3, spleen 4; occupancy > 0.5 of that organ's mask after the view's own warp, the largest
        if several) or 0, and a query cell may only match a support cell of the same identity. The episode's
        target organ is one of the three, so this refines the two-way rule of X02.
"""
import numpy as np
import torch
import torch.nn.functional as F

from ..data import augment
from ..data.supervoxel3d import body_mask
from ..models.alp import project
from . import hooks

M25 = {"policy": "match25"}
GRID, SIGMA, TAU, KEEP, MIN_CELLS = 32, 0.15, 0.1, 0.5, 16
SEEN = (1, 3, 4)


def body_cells(img):
    """256x256 view -> (bool[GRID*GRID] cells inside the body, float[GRID*GRID, 2] normalised centres)."""
    x = img.detach().cpu().numpy().astype(np.float64)
    lo, hi = x.min(), x.max()
    if not hi > lo:
        return None, None
    body = body_mask(255.0 * (x - lo) / (hi - lo))
    if not body.any():
        return None, None
    ys, xs = np.nonzero(body)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    k = x.shape[-1] // GRID
    c = (np.arange(GRID) + 0.5) * k
    yy, xx = np.meshgrid((c - y0) / (y1 - y0), (c - x0) / (x1 - x0), indexing="ij")
    inb = project(torch.from_numpy(body).float(), "occupancy", GRID).reshape(-1) > 0.5
    return inb.to(img.device), torch.from_numpy(np.stack([yy.reshape(-1), xx.reshape(-1)], 1)).float().to(img.device)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-4)


def identities(ctx):
    """Per-view long[GRID*GRID] organ identity (0, or a trained organ) from the full label plane, warped as
    the view was."""
    ep, preps = ctx.ep, ctx.extra["preps"]
    lab = {v: torch.from_numpy(preps[ep[v]["pid"]]["label"][ep[v]["plane"]]) for v in ("support", "query")}
    img = {v: torch.from_numpy(preps[ep[v]["pid"]]["image"][ep[v]["plane"]]) for v in ("support", "query")}
    occ = {v: [] for v in lab}
    for o in SEEN:
        out = augment.apply({v: (img[v], (lab[v] == o).float()) for v in lab}, ep["aug"])
        for v in lab:
            occ[v].append(project(out[v][1], "occupancy", GRID).reshape(-1))
    ids = {}
    for v in lab:
        best, arg = torch.stack(occ[v]).max(0)
        ident = torch.zeros(GRID * GRID, dtype=torch.long)
        ident[best > 0.5] = torch.tensor(SEEN)[arg[best > 0.5]]
        ids[v] = ident
    return ids["support"], ids["query"]


def match(sim, rq, rs, mq, ms, a, sham):
    """Detached matching. sim: nq x ns cosines; mq, ms: group of each cell (bool or long), matches stay
    within a group. Returns (keep bool[nq], target long[nq])."""
    cost = 1.0 - sim
    if a > 0:
        cost = cost + a * ((rq[:, None] - rs[None]) ** 2).sum(-1) / SIGMA ** 2
    cost = cost.masked_fill(mq[:, None] != ms[None, :], float("inf"))
    best, idx = cost.min(1)
    valid = torch.isfinite(best)
    keep = torch.zeros_like(valid)
    if valid.any():
        k = max(1, int(KEEP * int(valid.sum())))
        thr = best[valid].kthvalue(k).values
        keep = valid & (best <= thr)
    if sham:
        idx = (idx + sim.shape[1] // 2) % sim.shape[1]
    return keep, idx


@hooks.aux("xpatient")
def xpatient(ctx, params):
    if (ctx.ep or {}).get("type") != "labeled":
        return None
    bs, rs = body_cells(ctx.s_img)
    bq, rq = body_cells(ctx.q_img)
    if bs is None or bq is None or int(bs.sum()) < MIN_CELLS or int(bq.sum()) < MIN_CELLS:
        ctx.telemetry["xp_invalid"] = "too few body cells"
        return None
    D = ctx.fs_raw.shape[0]
    zs = unit(ctx.fs_raw.reshape(D, -1).t()[bs])
    zq = unit(ctx.fq_raw.reshape(D, -1).t()[bq])
    sim = zq @ zs.t()
    ms = (project(ctx.s_mask, "occupancy", GRID).reshape(-1) > 0.5)[bs]
    mq = (project(ctx.q_mask, "occupancy", GRID).reshape(-1) > 0.5)[bq]
    gs, gq = ms, mq
    if params.get("veto") == "full":
        i_s, i_q = identities(ctx)
        gs, gq = i_s.to(bs.device)[bs], i_q.to(bq.device)[bq]
        ctx.telemetry["xp_target_agree"] = float(((gq == ctx.target_class) == mq).float().mean())
    with torch.no_grad():
        keep, tgt = match(sim.detach(), rq[bq], rs[bs], gq, gs, float(params["a"]), bool(params["sham"]))
    if not keep.any():
        ctx.telemetry["xp_invalid"] = "no admissible match"
        return None
    loss = F.cross_entropy(sim[keep] / TAU, tgt[keep])
    ctx.telemetry["xp_kept"] = int(keep.sum())
    ctx.telemetry["xp_fg_kept"] = int((keep & mq).sum())
    if params.get("veto") == "full":
        ctx.telemetry["xp_org_kept"] = int((keep & (gq > 0)).sum())
    ctx.telemetry["xp_loss"] = float(loss.detach())
    return loss


def _arm(a, sham, note, veto=None):
    params = {"a": a, "sham": sham} if veto is None else {"a": a, "sham": sham, "veto": veto}
    return {"switches": {"aux": ({"name": "xpatient", "params": params, "weight": M25,
                                  "clip": None},)},
            "comparators": ["B00", "B01"], "kind": "train", "note": note}


ARMS = {
    "X01": _arm(0.3, False, "cross-patient contrastive matching, appearance + position (a = .3), match25"),
    "X01s": _arm(0.3, True, "X01 with targets rolled to a wrong support cell"),
    "X02": _arm(0.0, False, "cross-patient contrastive matching, appearance-only matching"),
    "X03": _arm(0.0, False, "X02 with matches confined to one organ identity (full label veto)", veto="full"),
}
