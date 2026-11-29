"""Prototype geometry, foreground weighting and consistency (spec §5), plus the T00 control (spec §6).

Conventions (spec §5 preamble)
* Rows are the 32x32 = 1024 feature sites in row-major order (the same flattening as ALP). Unit rows use
  the ALP cosine convention x / max(||x||, 1e-4). Similarities are FP32 except where §5 declares the
  detached CPU64 balanced assignment (G05).
* Hard auxiliary classes on the 32x32 grid: FG `occupancy > .5`, BG `occupancy <= .5`, occupancy from the
  episode's labeled/pseudo mask (ALP itself is not modified and keeps its own projection).
* Support banks are detached unless `live=True` (G08). Index sets, cluster memberships and assignments are
  always computed from detached values; live variants only recompute means/normalization on live rows.
* For class y and bank C_y: h_y(z) = max_a cos(z, a), D_y = 2(1 - h_y), m_y = h_y - h_{1-y}.

Bank builders
  alp_banks        standard ALP FG local windows + FG global, BG local windows (train windows 4x4)
  hard_rows        every hard-class support row
  sample_rows      exact-count uniform sample without replacement (predeclared episode seed)
  complete_linkage cosine distance, cut .20 (inclusive), ties merged by smallest member indices
  balanced_spherical  k=4, farthest-center init, five capacitated assignment/mean updates, N >= 4 required

Losses: compactness, fg_margin, sym_margin (class-balanced), class-mean attraction, soft anatomy-neighbour
attraction, and the S01/S02 consistency error with its rolled-reference sham.

An auxiliary population that is undefined on an episode (no query FG cell, fewer raw rows than the exact
count, N < 4 for k = 4, ...) makes the episode invalid for that arm: the aux returns None (lambda = 0 that
step) and the reason is journaled under `geo_invalid`. It is never silently replaced by another bank.
"""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from ..data import augment
from ..data import manifest as mf
from . import alp

GRID = 32
HARD = 0.5            # FG occupancy > .5, BG <= .5
MARGIN = 0.2
CUT = 0.20
K = 4
N_UPDATES = 5
SIGMA = 0.10
GAMMAS = (0.7, 1.3)
SHIFTS = ((8, 0), (-8, 0), (0, 8), (0, -8))   # (dy, dx) image pixels = one latent cell
CELL = 256 // GRID
TRAIN_WINDOW = 4


class GeometryError(RuntimeError):
    """A bank or population is undefined on this episode (e.g. N < k for the balanced bank)."""


# ---------------------------------------------------------------------------------------------- basics
def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(alp.EPS)


def rows(feat):
    """D x h x w -> (h*w) x D in row-major site order."""
    return feat.reshape(feat.shape[0], -1).t()


def hard_fg(mask, grid=GRID):
    """H x W binary mask -> (grid*grid,) bool, occupancy > .5 (row-major)."""
    return (alp.project(mask, "occupancy", grid) > HARD).reshape(-1)


def site_coords(grid=GRID, device=None):
    """Cell-centre coordinates in the normalized in-plane FOV, (grid*grid) x 2 as (y, x) in [0, 1]."""
    c = (torch.arange(grid, dtype=torch.float32, device=device) + 0.5) / grid
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], 1)


# ---------------------------------------------------------------------------------------------- banks
def alp_banks(sfeat, smask, mode="occupancy", window=TRAIN_WINDOW):
    """Standard ALP banks (same as ALP training inference): FG local + global, BG local; unit rows."""
    fg, bg = alp.banks(sfeat, alp.project(smask, mode, sfeat.shape[-1]), window)
    return unit(fg), unit(bg)


def sample_rows(n_rows, count, rng):
    """Uniform sample without replacement of exactly `count` of `n_rows` row indices, returned sorted."""
    if count > n_rows:
        raise GeometryError(f"cannot sample {count} of {n_rows} rows")
    return np.sort(rng.choice(n_rows, size=count, replace=False))


def complete_linkage(u, cut=CUT):
    """Complete-linkage agglomeration of unit rows under cosine distance 1 - cos (FP32), cut at `cut`.

    Merging continues while the smallest inter-cluster complete-linkage distance is <= cut (a dendrogram
    cut at height .20). Among exactly tied minima the pair with the lexicographically smallest
    (min member index, min member index) merges first. Returns clusters as sorted member lists, ordered by
    smallest member; singletons are retained.
    """
    u = np.asarray(u, dtype=np.float32)
    n = u.shape[0]
    if n == 0:
        return []
    d = (np.float32(1) - u @ u.T).astype(np.float32)
    np.fill_diagonal(d, np.inf)
    members = {i: [i] for i in range(n)}
    # Invariant: the slot index of a cluster is its smallest member, so the first row-major occurrence
    # of the minimum in the symmetric matrix is the tie-break pair (smallest i, then smallest j).
    while len(members) > 1:
        flat = int(np.argmin(d))
        i, j = divmod(flat, n)
        if not float(d[i, j]) <= cut:
            break
        a, b = min(i, j), max(i, j)
        merged = np.maximum(d[a], d[b])
        d[a, :] = merged
        d[:, a] = merged
        d[a, a] = np.inf
        d[b, :] = np.inf
        d[:, b] = np.inf
        members[a] = sorted(members[a] + members.pop(b))
    return [members[k] for k in sorted(members)]


def capacitated_assign(cost):
    """Exact min-total-cost assignment of N rows to k centers with every center receiving floor(N/k) or
    ceil(N/k) rows (CPU64, detached). Successive shortest paths on the row/center transportation graph:
    each center has floor(N/k) slots at cost -BIG and, if N mod k > 0, one more slot at cost 0, which
    enforces both capacity bounds. Exact ties: fewer reassignment hops, then the smallest center index.
    Returns an int array of center indices."""
    cost = np.asarray(cost, dtype=np.float64)
    n, k = cost.shape
    q, r = divmod(n, k)
    big = 4.0 * n + 4.0
    cap = q + (1 if r else 0)
    assign = np.full(n, -1, dtype=np.int64)
    count = np.zeros(k, dtype=np.int64)
    for i in range(n):
        # residual arcs between centers: move one row j from a to b at cost c[j,b] - c[j,a]
        arc = np.full((k, k), np.inf)
        via = np.full((k, k), -1, dtype=np.int64)
        for a in range(k):
            js = np.nonzero(assign == a)[0]
            if len(js):
                delta = cost[js] - cost[js, a][:, None]
                best = np.argmin(delta, axis=0)            # first (smallest) row index on ties
                arc[a] = delta[best, np.arange(k)]
                via[a] = js[best]
        np.fill_diagonal(arc, np.inf)
        dist = cost[i].copy()
        pred = np.full(k, -1, dtype=np.int64)
        for _ in range(k - 1):
            changed = False
            for a in range(k):
                for b in range(k):
                    if dist[a] + arc[a, b] < dist[b]:
                        dist[b] = dist[a] + arc[a, b]
                        pred[b] = a
                        changed = True
            if not changed:
                break
        marg = np.where(count < q, -big, np.where(count < cap, 0.0, np.inf))
        total = dist + marg
        z = int(np.argmin(total))
        if not np.isfinite(total[z]):
            raise GeometryError("capacitated assignment infeasible")
        # walk back: the row that moved from pred[b] into b, then row i into the first center
        b = z
        count[z] += 1
        hops = 0
        while pred[b] != -1:
            hops += 1
            if hops > k:
                raise GeometryError("capacitated assignment: cyclic predecessor chain")
            a = int(pred[b])
            assign[via[a, b]] = b
            b = a
        assign[i] = b
    return assign


def balanced_spherical(u, k=K, n_updates=N_UPDATES):
    """Balanced spherical k-means on unit rows (detached CPU64). Returns (members, centers) with members
    a list of k sorted index lists and centers a k x D float64 unit array.

    Initialization (deterministic farthest-center in cosine distance): first center is the row with the
    largest cosine to the normalized class mean; each next center is the row maximizing its minimum
    cosine distance to the chosen centers (smallest row index on ties, chosen rows excluded). Then
    `n_updates` rounds of capacitated assignment (capacities floor(N/k)..ceil(N/k)) and unit-normalized
    means. N >= k is required; no ghost center."""
    u = np.asarray(u, dtype=np.float64)
    n = u.shape[0]
    if n < k:
        raise GeometryError(f"balanced k={k} bank needs N >= {k}, got {n}")
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), alp.EPS)
    mean = u.mean(0)
    mean = mean / max(np.linalg.norm(mean), alp.EPS)
    chosen = [int(np.argmax(u @ mean))]
    mind = 1.0 - u @ u[chosen[0]]
    while len(chosen) < k:
        cand = mind.copy()
        cand[chosen] = -np.inf
        nxt = int(np.argmax(cand))
        chosen.append(nxt)
        mind = np.minimum(mind, 1.0 - u @ u[nxt])
    centers = u[chosen]
    assign = None
    for _ in range(n_updates):
        assign = capacitated_assign(1.0 - u @ centers.T)
        centers = np.stack([u[assign == c].mean(0) for c in range(k)])
        centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), alp.EPS)
    members = [np.nonzero(assign == c)[0].tolist() for c in range(k)]
    return members, centers


def member_means(urows, members):
    """Unit-normalized mean of member unit rows (torch; live or detached as `urows` is)."""
    return unit(torch.stack([urows[torch.as_tensor(m, device=urows.device)].mean(0) for m in members]))


def class_rows(feat, mask, live=False):
    """(unit FG rows, unit BG rows, fg index, bg index) of a support/query map under hard classes."""
    f = feat if live else feat.detach()
    u = unit(rows(f))
    fg = hard_fg(mask, feat.shape[-1])
    return u[fg], u[~fg], torch.nonzero(fg)[:, 0], torch.nonzero(~fg)[:, 0]


def build_bank(kind, sfeat, smask, cls, *, live=False, mode="occupancy", count=None, rng=None):
    """Unit bank for class `cls` (1 FG, 0 BG) of type kind in {alp, raw, sampled, cluster, balanced4, mean}.
    Returns (bank, info) with info = {"n": anchors, "pop": candidate rows}."""
    if kind == "alp":
        fg, bg = alp_banks(sfeat if live else sfeat.detach(), smask, mode)
        b = fg if cls == 1 else bg
        return b, {"n": int(b.shape[0]), "pop": int(b.shape[0])}
    ufg, ubg, _, _ = class_rows(sfeat, smask, live)
    u = ufg if cls == 1 else ubg
    n = int(u.shape[0])
    if n == 0:
        raise GeometryError(f"no hard {'FG' if cls else 'BG'} support row")
    if kind == "raw":
        return u, {"n": n, "pop": n}
    if kind == "sampled":
        idx = sample_rows(n, int(count), rng)
        return u[torch.as_tensor(idx, device=u.device)], {"n": int(count), "pop": n}
    if kind == "mean":
        return unit(u.mean(0, keepdim=True)), {"n": 1, "pop": n}
    ud = u.detach().float().cpu().numpy()
    if kind == "cluster":
        members = complete_linkage(ud)
    elif kind == "balanced4":
        members, _ = balanced_spherical(ud)
    else:
        raise ValueError(kind)
    return member_means(u, members), {"n": len(members), "pop": n,
                                      "singletons": sum(len(m) == 1 for m in members)}


# ---------------------------------------------------------------------------------------------- losses
def nearest(z, bank):
    """z: N x D unit rows, bank: n x D unit -> (h, argmax) with h = max_a cos(z, a), FP32."""
    s = z.float() @ bank.float().t()
    return s.max(1)


def compactness(zq_fg, bank_fg):
    """mean over query FG of D_1(z) = 2 (1 - h_1(z))."""
    return (2 * (1 - nearest(zq_fg, bank_fg)[0])).mean()


def fg_margin(zq_fg, bank_fg, bank_bg, margin=MARGIN):
    """mean over query FG of max(0, margin - (h_1 - h_0))."""
    m = nearest(zq_fg, bank_fg)[0] - nearest(zq_fg, bank_bg)[0]
    return F.relu(margin - m).mean()


def sym_margin(zq_fg, zq_bg, bank_fg, bank_bg, margin=MARGIN):
    """Class-balanced: (mean_FG max(0, .2 - m_1) + mean_BG max(0, .2 - m_0)) / 2."""
    m1 = nearest(zq_fg, bank_fg)[0] - nearest(zq_fg, bank_bg)[0]
    m0 = nearest(zq_bg, bank_bg)[0] - nearest(zq_bg, bank_fg)[0]
    return 0.5 * (F.relu(margin - m1).mean() + F.relu(margin - m0).mean())


def mean_attraction(zq_fg, zq_bg, mu_fg, mu_bg):
    """G09a: equal FG/BG class means of 2 (1 - cos(z, mu_class)); mu are 1 x D unit."""
    return 0.5 * ((2 * (1 - zq_fg @ mu_fg[0])).mean() + (2 * (1 - zq_bg @ mu_bg[0])).mean())


def neighbour_attraction_class(zq, rq, ws, rs, sigma=SIGMA):
    """mean_i sum_j pi_ij 2 (1 - cos(z_i, w_j)), pi_ij ∝ exp(-||r_i - r_j||^2 / (2 sigma^2)) over the
    same-class support rows j. zq, ws unit rows; rq, rs normalized coordinates."""
    d2 = ((rq[:, None, :] - rs[None, :, :]) ** 2).sum(-1)
    pi = F.softmax(-d2 / (2 * sigma ** 2), dim=1)
    return (pi * (2 * (1 - zq @ ws.t()))).sum(1).mean()


def roll_reference(ref, sizes):
    """S01s/S02s sham: cyclically roll reference scores by one anchor within each class block.
    ref: N x (sum sizes). Returns (rolled, changed_overall, changed_per_class)."""
    out, per, s = [], [], 0
    for n in sizes:
        blk = ref[:, s:s + n]
        rb = torch.roll(blk, 1, dims=1)
        per.append(not torch.equal(rb, blk))
        out.append(rb)
        s += n
    rolled = torch.cat(out, 1)
    return rolled, (not torch.equal(rolled, ref)), per


def consistency(z_new, anchors, ref):
    """mean_{i,j} (cos(z_i(x'), a_j) - ref_ij)^2, ref detached."""
    return ((z_new.float() @ anchors.float().t() - ref.detach()) ** 2).mean()


# ---------------------------------------------------------------------------------------------- views
def s01_gamma(fold, episode_id):
    """Frozen S01 gamma from {.7, 1.3}: SeedSequence(2024, spawn_key=(fold, 7, episode_id))."""
    return GAMMAS[int(mf.rng_for(fold, "s01", int(episode_id)).integers(len(GAMMAS)))]


def s02_shift(fold, episode_id):
    """Frozen S02 translation (dy, dx) from SHIFTS: SeedSequence(2024, spawn_key=(fold, 7, episode_id, 1))
    (the S01 purpose with one extra key, so it is independent of the S01 gamma and the data stream)."""
    return SHIFTS[int(mf.rng_for(fold, "s01", int(episode_id), 1).integers(len(SHIFTS)))]


def translate(img, dy, dx):
    """out[y, x] = img[y - dy, x - dx]; zero (standardized units) where the source is outside."""
    H, W = img.shape
    out = torch.zeros_like(img)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = img[ys, xs]
    return out


def shift_pairs(dy, dx, grid=GRID):
    """Site pairs (new view site, original site) for a shift of (dy, dx) image pixels = (dy/8, dx/8)
    cells: new site (r, c) shows original site (r - sy, c - sx). Only the valid intersection is kept."""
    sy, sx = dy // CELL, dx // CELL
    r = torch.arange(grid)
    rr, cc = torch.meshgrid(r, r, indexing="ij")
    ro, co = rr - sy, cc - sx
    ok = (ro >= 0) & (ro < grid) & (co >= 0) & (co < grid)
    new = (rr * grid + cc)[ok]
    orig = (ro * grid + co)[ok]
    return new, orig


@contextlib.contextmanager
def preserved_buffers(module):
    """Run an extra train-mode forward on scratch copies of every buffer (BN running mean/var,
    num_batches_tracked), then put the original buffer tensors back untouched. Train-mode batch
    statistics are used as usual, but no running-stat update survives, and the original buffers are
    never written in place (an in-place restore would invalidate tensors the base forward's autograd
    graph saved)."""
    saved = []
    for m in module.modules():
        for n, b in list(m._buffers.items()):
            if b is not None:
                saved.append((m, n, b))
                m._buffers[n] = b.detach().clone()
    try:
        yield
    finally:
        for m, n, b in saved:
            m._buffers[n] = b


def extra_query_features(ctx, q_view):
    """Encode [support, transformed query] as a batch of two under the current (train) mode semantics and
    discard the extra running-stat updates. Returns the D x 32 x 32 features of the new query view."""
    enc = ctx.model.encoder
    x = torch.stack([ctx.s_img[None].expand(3, *ctx.s_img.shape),
                     q_view[None].expand(3, *q_view.shape)])
    with preserved_buffers(enc):
        feats = enc(x)
    return feats[1]


# ---------------------------------------------------------------------------------------------- clustered scorer (G10)
def clustered_banks(sfeat, smask, live=False):
    """G05 four centers per class on hard support classes; memberships detached (CPU64), means on
    `live`/detached unit rows. Raises GeometryError if a class has fewer than four rows."""
    ufg, ubg, _, _ = class_rows(sfeat, smask, live)
    out = []
    for u in (ubg, ufg):
        members, _ = balanced_spherical(u.detach().float().cpu().numpy())
        out.append(member_means(u, members))
    return out[0], out[1]


def clustered_logits(qfeat, sfeat, smask, live=False, out_size=256):
    """ALP scale and aggregation with the four-center banks instead of local/global pooling."""
    D, h, w = qfeat.shape
    bg, fg = clustered_banks(sfeat, smask, live)
    q = rows(qfeat)
    lg = torch.stack([alp.class_logit(q, bg), alp.class_logit(q, fg)]).reshape(2, h, w)
    return F.interpolate(lg[None], size=(out_size, out_size), mode="bilinear", align_corners=False)[0]


# ---------------------------------------------------------------------------------------------- G11 helper
def compose_bank(donor_rows, counts, rng):
    """Frozen support-composition helper: exact-count uniform draw without replacement from each donor's
    unit rows (list of n_d x D), concatenated in donor order. Total anchor count is sum(counts)."""
    parts = []
    for u, c in zip(donor_rows, counts):
        idx = sample_rows(int(u.shape[0]), int(c), rng)
        parts.append(u[torch.as_tensor(idx, device=u.device)])
    return torch.cat(parts, 0)
