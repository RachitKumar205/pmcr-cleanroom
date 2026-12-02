"""CAL01 threshold locking (spec/cal01-dev-calibration.md)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from cleanroom.eval import fp01  # noqa: E402
import cal01_analysis as C  # noqa: E402


def _vol(rng, shift):
    m = rng.normal(0, 1, size=(8, 16, 16))
    gt = np.zeros(m.shape, bool)
    gt[2:5, 4:10, 4:10] = True
    m[gt] += 3.0
    return fp01.volume_hist(m - shift, gt)        # shift > 0: margins biased low -> best threshold below 0


def test_lock_finds_the_dice_optimum_on_development_only():
    rng = np.random.default_rng(1)
    dev = {(p, o): _vol(rng, -1.0) for p in range(4) for o in (1, 3, 4)}   # biased high: best threshold > 0
    j, obj = C.lock(dev)
    t = fp01.EDGES[j]
    assert t > 0 and -5 <= t <= 5
    brute = max(np.mean([fp01.at_threshold(h, k)["dice"] for h in dev.values()]) for k in C.CAND)
    assert abs(obj.max() - brute) < 1e-12


def test_lock_ties_go_to_the_edge_closest_to_zero():
    h = {s: np.zeros(fp01.NBINS, np.int64) for s in fp01.SETS}
    h["pos"][fp01.NBINS - 1] = 5                   # all positives far above, no negatives: every edge ties
    j, _ = C.lock({(0, 1): h})
    assert j == fp01.ZERO


def test_load_dev_rejects_unseen_organ(tmp_path):
    d = tmp_path / "fold0" / "readouts" / "CAL01-B00"
    d.mkdir(parents=True)
    h = np.zeros(fp01.NBINS, np.int64)
    np.savez(d / "dev_hist.npz", edges=fp01.EDGES, **{f"d5_o2_{s}": h for s in fp01.SETS})
    import pytest
    with pytest.raises(AssertionError):
        C.load_dev(str(tmp_path), "B00", 0)
