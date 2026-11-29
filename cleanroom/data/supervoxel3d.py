"""3D Felzenszwalb region map for the common SSL episodes (spec §1, "3D SSL regions and admissibility",
rule `ssl-admissibility-v2`).

Graph input: I_graph = 255 (I - min) / (max - min) in floating point, with one patient-wide min/max over
the resized (pre-z-score) scalar images of the eligible planes; model images keep the scan z-score.
Built separately on every maximal contiguous run of Setting-2-eligible native planes (no adjacency
across an excluded gap). 26-neighbour graph on the normalized scalar intensities; an edge with offset
(dz, dy, dx) weighs |I_a - I_b| * sqrt((dz*sz)^2 + (dy*sy)^2 + (dx*sx)^2) / (sqrt(dz^2+dy^2+dx^2) * sx),
with sy, sx the effective in-plane spacings after resize and sz the actual distance of that plane pair.
Edges are sorted by weight with ties broken by the endpoint lattice indices (a, b), a < b. Pass 1
merges when the weight is strictly below both components' max_internal_edge + scale/size (scale=1/255,
no smoothing). Pass 2 visits the edges in the same order and merges neighbours if either component has
fewer than min_size voxels (5000).

Partition first, mask second: on each eligible plane an image-only body mask (I_graph > 10, largest
8-connected component with ties to the smallest row-major pixel index, enclosed holes filled through
4-connected background) sets region IDs outside it to 0. Inside, IDs are distinct and positive
(graph label + 1 + run offset), so a graph region of label 0 is kept.
"""
import math

import numpy as np
from scipy import ndimage

RULE = "ssl-admissibility-v2"
BODY_THRESHOLD = 10.0

OFFSETS = [(1, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] + [(0, 1, -1), (0, 1, 0), (0, 1, 1), (0, 0, 1)]


def contiguous_runs(eligible):
    """Maximal runs [start, stop) of True in a boolean plane mask."""
    runs, start = [], None
    for i, e in enumerate(list(eligible) + [False]):
        if e and start is None:
            start = i
        elif not e and start is not None:
            runs.append((start, i))
            start = None
    return runs


def build_edges(vol, sz, sy, sx):
    """All forward 26-neighbour edges: (a, b, w) with a < b as flat indices, sorted (w, a, b)."""
    Z, H, W = vol.shape
    flat = vol.reshape(-1).astype(np.float64)
    idx = np.arange(Z * H * W, dtype=np.int64).reshape(Z, H, W)
    A, B, Wt = [], [], []
    for dz, dy, dx in OFFSETS:
        if dz and Z < 2:
            continue
        zs, ze = 0, Z - dz
        ys, ye = max(0, -dy), H - max(0, dy)
        xs, xe = max(0, -dx), W - max(0, dx)
        a = idx[zs:ze, ys:ye, xs:xe]
        b = idx[zs + dz:ze + dz, ys + dy:ye + dy, xs + dx:xe + dx]
        diff = np.abs(flat[a] - flat[b])
        unit = math.sqrt(dz * dz + dy * dy + dx * dx) * sx
        if dz:
            dzs = np.asarray(sz, dtype=np.float64)[zs:ze][:, None, None]   # distance of each plane pair
            fac = np.sqrt((dzs * dz) ** 2 + (dy * sy) ** 2 + (dx * sx) ** 2) / unit
        else:
            fac = math.sqrt((dy * sy) ** 2 + (dx * sx) ** 2) / unit
        A.append(a.reshape(-1))
        B.append(b.reshape(-1))
        Wt.append((diff * fac).reshape(-1))
    a, b, w = np.concatenate(A), np.concatenate(B), np.concatenate(Wt)
    order = np.lexsort((b, a, w))
    return a[order], b[order], w[order]


def felzenszwalb3d(vol, sz, sy, sx, scale=1.0 / 255, min_size=5000, chunk=1 << 20):
    """Region labels (Z x H x W, 0..R-1) of one contiguous plane run."""
    n = vol.size
    a_all, b_all, w_all = build_edges(vol, sz, sy, sx)
    parent = list(range(n))
    size = [1] * n
    internal = [0.0] * n

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for pass_no in (1, 2):
        for s in range(0, len(a_all), chunk):
            for a, b, w in zip(a_all[s:s + chunk].tolist(), b_all[s:s + chunk].tolist(), w_all[s:s + chunk].tolist()):
                ra, rb = find(a), find(b)
                if ra == rb:
                    continue
                if pass_no == 1:
                    if not (w < internal[ra] + scale / size[ra] and w < internal[rb] + scale / size[rb]):
                        continue
                elif size[ra] >= min_size and size[rb] >= min_size:
                    continue
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                size[ra] += size[rb]
                if pass_no == 1:
                    internal[ra] = max(internal[ra], internal[rb], w)
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    _, lab = np.unique(roots, return_inverse=True)
    return lab.reshape(vol.shape).astype(np.int32)


def graph_image(resized, eligible):
    """Resized scalar image (Z x H x W, before z-score) -> float64 I_graph in [0, 255] on eligible planes."""
    ref = np.asarray(resized, dtype=np.float64)[eligible]
    lo, hi = float(ref.min()), float(ref.max())
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError(f"graph intensity range not finite and positive ({lo}, {hi})")
    return 255.0 * (np.asarray(resized, dtype=np.float64) - lo) / (hi - lo), (lo, hi)


def body_mask(plane, threshold=BODY_THRESHOLD):
    """Image-only body mask of one I_graph plane: > threshold, largest 8-connected component (ties to the
    component holding the smallest row-major pixel index), holes filled via 4-connected background."""
    m = plane > threshold
    if not m.any():
        return m
    lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))  # labels numbered in raster order
    sizes = np.bincount(lab.reshape(-1), minlength=n + 1)[1:]
    keep = int(np.argmax(sizes)) + 1  # first maximum = smallest first row-major pixel among ties
    return ndimage.binary_fill_holes(lab == keep, structure=ndimage.generate_binary_structure(2, 1))


def region_map(prep, scale=1.0 / 255, min_size=5000):
    """Region map over a prepared training scan: -1 on ineligible planes, 0 outside the body mask, otherwise
    a positive region ID unique across runs. Returns (regions, runs, info)."""
    elig = prep["eligible"]
    g, rng = graph_image(prep["resized"], elig)
    sy, sx = prep["spacing_eff"]
    z = np.asarray(prep["z_pos"])
    out = np.full(g.shape, -1, dtype=np.int32)
    runs, base = contiguous_runs(elig), 1
    body_px = {}
    for s, e in runs:
        sz = np.diff(z[s:e]) if e - s > 1 else np.zeros(0)
        lab = felzenszwalb3d(g[s:e], sz, sy, sx, scale, min_size) + base
        base = int(lab.max()) + 1
        for k, zz in enumerate(range(s, e)):
            bm = body_mask(g[zz])
            body_px[zz] = int(bm.sum())
            out[zz] = np.where(bm, lab[k], 0)
    return out, runs, {"graph_range": list(rng), "body_pixels": body_px}


def ssl_pairs(regions, runs, min_pixels=200):
    """Candidate SSL draws per region: adjacent native-plane pairs (z, z+1) inside one run where the
    post-masked region has >= min_pixels pixels on both planes (IDs <= 0 never qualify).
    Returns {region: [z, ...]} (pair = (z, z+1))."""
    pairs = {}
    for s, e in runs:
        for zz in range(s, e - 1):
            r0, c0 = np.unique(regions[zz], return_counts=True)
            r1, c1 = np.unique(regions[zz + 1], return_counts=True)
            ok0 = set(r0[c0 >= min_pixels].tolist())
            for r in r1[c1 >= min_pixels].tolist():
                if r in ok0 and r > 0:
                    pairs.setdefault(int(r), []).append(zz)
    return pairs
