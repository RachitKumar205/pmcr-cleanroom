"""FP01 histograms and CR11 tap readouts (spec/crr-mechanism-readouts.md)."""
import numpy as np
import pytest
import torch

from cleanroom import arms
from cleanroom.eval import fp01
from cleanroom.models import crr as C
from test_crr import _ctx, _feats, _head


def test_edges_and_zero_index():
    assert len(fp01.EDGES) == 1601 and fp01.EDGES[fp01.ZERO] == 0.0


def test_hist_threshold_is_exact_at_edges_and_matches_counts():
    rng = np.random.default_rng(0)
    margin = rng.normal(0, 3, size=(6, 20, 20)).round(2)       # many values land exactly on 0.05 edges
    margin[0, 0, 0] = 0.0                                      # exactly on the EP2 threshold: background
    margin[1, 0, 0] = 99.0                                     # clipped into the top bin
    margin[1, 0, 1] = -99.0
    gt = np.zeros(margin.shape, bool)
    gt[1:3, 5:12, 5:12] = True                                 # organ on slices 1-2 only
    hs = fp01.volume_hist(margin, gt)
    assert sum(int(h.sum()) for h in hs.values()) == margin.size
    for j in (fp01.ZERO, fp01.ZERO + 1, fp01.ZERO - 7, 3, 1590):
        t = fp01.EDGES[j]
        pred = margin > t
        c = fp01.at_threshold(hs, j)
        assert c["tp"] == int((pred & gt).sum()) and c["fn"] == int((~pred & gt).sum())
        present = gt.reshape(6, -1).any(1)
        fp = (pred & ~gt).reshape(6, -1).sum(1)
        assert c["fp_present"] == int(fp[present].sum()) and c["fp_absent"] == int(fp[~present].sum())


def test_check_against_row_raises_on_mismatch():
    margin = np.array([[[1.0, -1.0], [0.5, -0.2]]])
    gt = np.array([[[True, False], [False, False]]])
    hs = fp01.volume_hist(margin, gt)
    fp01.check_against_row(hs, {"tp": 1, "fp": 1, "fn": 0, "fold": 0, "query": 1, "organ": 2})
    with pytest.raises(ValueError):
        fp01.check_against_row(hs, {"tp": 1, "fp": 0, "fn": 0, "fold": 0, "query": 1, "organ": 2})


def test_recall_edge_and_auc():
    pos = np.zeros(fp01.NBINS, np.int64)
    pos[fp01.ZERO + 10: fp01.ZERO + 20] = 10                  # 100 positives above 0.5
    j = fp01.recall_edge(pos, 0.5)
    assert abs(fp01.above(pos, j) / 100 - 0.5) <= 0.1
    neg_low = np.zeros(fp01.NBINS, np.int64)
    neg_low[: fp01.ZERO] = 1
    assert fp01.auc(pos, neg_low) == 1.0
    assert abs(fp01.auc(pos, pos) - 0.5) < 1e-12


@pytest.mark.parametrize("kernel_mode", ["static", "dynamic"])
def test_tap_readouts_decompose_the_kernel(kernel_mode):
    fs, fq = _feats(3)
    out = {}
    for ro in ("native", "taps_center", "taps_neighbors", "taps_none"):
        h = _head(kernel_mode=kernel_mode, readout=ro).eval()
        with torch.no_grad():
            h.bias.normal_()                                   # non-zero bias so the bias-only term is visible
            out[ro] = h(fs, fq, _ctx(training=False))[1] - fq
    torch.testing.assert_close(out["taps_center"] + out["taps_neighbors"] - out["taps_none"], out["native"],
                               rtol=1e-5, atol=1e-5)
    assert out["taps_none"].shape == fq.shape


def test_center_readout_is_a_1x1_residual():
    fs, fq = _feats(4)
    h = _head(kernel_mode="static", readout="taps_center").eval()
    with torch.no_grad():
        h.bias.normal_()
        y = h(fs, fq, _ctx(training=False))[1]
        k = h.K.shape[-1] if h.K.dim() == 4 else int(round(h.taps ** 0.5))
        Kc = h.K.reshape(h.K.shape[0], h.K.shape[1], -1)[:, :, h.taps // 2]
        ref = fq + torch.einsum("oi,ihw->ohw", Kc, fq) + h.bias[:, None, None]
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    assert k == 3


def test_tap_readouts_refuse_training_and_registry_resolves():
    h = _head(readout="taps_center")
    fs, fq = _feats(5)
    with pytest.raises(C.CRRError):
        h(fs, fq, _ctx(training=True))
    for p in ("C02", "C01"):
        for lab, ro in (("center", "taps_center"), ("neighbors", "taps_neighbors"), ("biasonly", "taps_none")):
            rec = arms.resolve(f"CR11-{p}-{lab}")
            assert rec["kind"] == "frozen" and rec["parent"] == p
            assert rec["switches"]["head"]["params"]["readout"] == ro
            parent = arms.resolve(p)["switches"]["head"]["params"]
            assert rec["switches"]["head"]["params"].get("kernel_mode", "dynamic") == \
                parent.get("kernel_mode", "dynamic")
