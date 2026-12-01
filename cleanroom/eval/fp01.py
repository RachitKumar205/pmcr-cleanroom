"""FP01 (spec/crr-mechanism-readouts.md): where a refinement removes false positives.

Margins (native-grid FG-BG margins, exactly as EP2 thresholds them) are binned per query volume and organ
into fixed right-closed bins (e_{i-1}, e_i] on [-40, 40] with width 0.05, clipped into the end bins, for
three disjoint voxel sets: pos (organ voxels), neg_present (background on slices that contain the organ)
and neg_absent (background on slices without it). With right-closed bins, count(margin > e_j) is the sum
of the bins above edge j, so thresholds at bin edges are exact and the EP2 threshold 0 is edge 800.
Query labels are used for scoring only.
"""
import numpy as np

LO, HI, WIDTH = -40.0, 40.0, 0.05
EDGES = np.round(np.linspace(LO, HI, int(round((HI - LO) / WIDTH)) + 1), 6)
NBINS = len(EDGES) - 1
ZERO = int(np.searchsorted(EDGES, 0.0))          # index of edge 0.0
SETS = ("pos", "neg_present", "neg_absent")


def bin_index(x):
    """Right-closed bin of each value: (e_{i-1}, e_i] -> i-1; values <= LO go to bin 0, > HI to the last."""
    i = np.searchsorted(EDGES, np.asarray(x, dtype=np.float64), side="left") - 1
    return np.clip(i, 0, NBINS - 1)


def volume_hist(margin, gt):
    """margin: (Z, H, W) float; gt: (Z, H, W) bool. Returns {set: int64 counts[NBINS]}."""
    gt = np.asarray(gt, dtype=bool)
    present = gt.reshape(gt.shape[0], -1).any(1)
    slab = np.broadcast_to(present[:, None, None], gt.shape)
    sel = {"pos": gt, "neg_present": ~gt & slab, "neg_absent": ~gt & ~slab}
    return {k: np.bincount(bin_index(margin[m]), minlength=NBINS).astype(np.int64) for k, m in sel.items()}


def above(h, j):
    """Count with margin > EDGES[j] (exact at edges; clipped tails sit in the end bins)."""
    return int(h[j:].sum())


def at_threshold(hs, j=ZERO):
    """Counts at threshold EDGES[j] for a dict of the three set histograms (or summed histograms)."""
    tp = above(hs["pos"], j)
    fn = int(hs["pos"].sum()) - tp
    fpp, fpa = above(hs["neg_present"], j), above(hs["neg_absent"], j)
    fp = fpp + fpa
    dice = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    rec = None if tp + fn == 0 else tp / (tp + fn)
    return {"tp": tp, "fn": fn, "fp": fp, "fp_present": fpp, "fp_absent": fpa, "recall": rec, "dice": dice,
            "threshold": float(EDGES[j])}


def auc(pos, neg):
    """P(margin_pos > margin_neg) + 0.5 P(same bin), from histograms."""
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return None
    below = np.concatenate([[0], np.cumsum(neg)[:-1]])
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def recall_edge(hpos, target):
    """Edge index whose recall (margin > edge) is closest to target (ties: the higher threshold)."""
    P = hpos.sum()
    if P == 0:
        raise ValueError("no positive voxels")
    tail = np.concatenate([np.cumsum(hpos[::-1])[::-1], [0]])     # tail[j] = count(margin > EDGES[j])
    rec = tail / P
    d = np.abs(rec - target)
    best = np.flatnonzero(d == d.min())
    return int(best.max())


def check_against_row(hs, row):
    """The tau = 0 counts must equal the EP2 row (tp, fp, fn); a mismatch is an error."""
    c = at_threshold(hs, ZERO)
    for k in ("tp", "fp", "fn"):
        if c[k] != row[k]:
            raise ValueError(f"FP01 histogram/EP2 mismatch for {k}: {c[k]} vs {row[k]} "
                             f"(fold {row['fold']} q{row['query']} organ {row['organ']})")
    return c
