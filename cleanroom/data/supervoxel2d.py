"""2D Felzenszwalb regions for the B09 SSL comparator (spec §2, `B09`).

Each Setting-2-eligible resized plane is segmented independently: per-plane min-max input
I = (x - min) / (max - min) in [0, 1] (a constant plane is an error), Gaussian smoothing sigma = 0.8
(scipy.ndimage, reflect border), 8-neighbour graph with edge weight |I_a - I_b|, edges sorted by weight with
ties broken by the endpoint indices (a, b), a < b. Pass 1 merges when the weight is strictly below both
components' max_internal_edge + k / size; pass 2 visits the edges in the same order and merges neighbours
if either component has fewer than min_size (400) pixels.

Merge constant: the released parameter scale = 100 is applied as k = scale / 255 on the [0, 1] input, the
same convention as the common 3D rule (released scale = 1 -> merge constant 1/255 on the 255-range graph
input), i.e. k = 100 on a 255-range image. Min-max per plane is invariant to the per-scan z-score, so the
cached z-scored image gives the same input as the resized one up to float rounding.

The common post-mask step of `ssl-admissibility-v2` is kept: IDs outside the image-only body mask of the
3D rule are set to 0 (the body mask is read back exactly from the cached 3D region map, where an eligible
pixel is > 0 iff it is inside the body mask). Inside the mask IDs are graph label + 1 (positive, distinct
within the plane); ineligible planes are -1. Region IDs are per plane: B09 support and query are the same
plane, so no cross-plane identity is implied.
"""
import numpy as np
from scipy import ndimage

RULE = "b09-felzenszwalb2d-v1"
SCALE, SIGMA, MIN_SIZE, MIN_PIXELS = 100.0, 0.8, 400, 200

# forward 8-neighbour offsets (dy, dx)
OFFSETS = [(0, 1), (1, -1), (1, 0), (1, 1)]


def plane_input(plane):
    x = np.asarray(plane, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError(f"plane intensity range not finite and positive ({lo}, {hi})")
    return (x - lo) / (hi - lo)


def build_edges(img):
    H, W = img.shape
    flat = img.reshape(-1)
    idx = np.arange(H * W, dtype=np.int64).reshape(H, W)
    A, B, Wt = [], [], []
    for dy, dx in OFFSETS:
        ys, ye = max(0, -dy), H - max(0, dy)
        xs, xe = max(0, -dx), W - max(0, dx)
        a = idx[ys:ye, xs:xe].reshape(-1)
        b = idx[ys + dy:ye + dy, xs + dx:xe + dx].reshape(-1)
        A.append(a)
        B.append(b)
        Wt.append(np.abs(flat[a] - flat[b]))
    a, b, w = np.concatenate(A), np.concatenate(B), np.concatenate(Wt)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((hi, lo, w))
    return lo[order], hi[order], w[order]


def felzenszwalb2d(plane, scale=SCALE, sigma=SIGMA, min_size=MIN_SIZE, normalize=True):
    """Labels 0..R-1 (H x W) of one plane. normalize=True applies the per-plane min-max input."""
    img = plane_input(plane) if normalize else np.asarray(plane, dtype=np.float64)
    if sigma > 0:
        img = ndimage.gaussian_filter(img, sigma)
    k = scale / 255.0
    n = img.size
    a_all, b_all, w_all = build_edges(img)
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

    a_l, b_l, w_l = a_all.tolist(), b_all.tolist(), w_all.tolist()
    for pass_no in (1, 2):
        for a, b, w in zip(a_l, b_l, w_l):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            if pass_no == 1:
                if not (w < internal[ra] + k / size[ra] and w < internal[rb] + k / size[rb]):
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
    return lab.reshape(img.shape).astype(np.int32)


def region_map2d(image, eligible, regions3d, **kw):
    """image: Z x H x W (cached z-scored or resized), eligible: Z bool, regions3d: cached 3D map (for the
    body mask). Returns Z x H x W int32: -1 ineligible, 0 outside the body mask, else per-plane ID > 0."""
    out = np.full(np.asarray(image).shape, -1, dtype=np.int32)
    for z in np.nonzero(eligible)[0]:
        lab = felzenszwalb2d(image[z], **kw) + 1
        out[z] = np.where(regions3d[z] > 0, lab, 0)
    return out


def plane_pools(regions2d, min_pixels=MIN_PIXELS):
    """{plane: [region, ...]} of post-masked regions with >= min_pixels pixels (IDs <= 0 never qualify)."""
    pools = {}
    for z in range(regions2d.shape[0]):
        r, c = np.unique(regions2d[z], return_counts=True)
        ok = [int(x) for x, n in zip(r.tolist(), c.tolist()) if x > 0 and n >= min_pixels]
        if ok:
            pools[z] = ok
    return pools
