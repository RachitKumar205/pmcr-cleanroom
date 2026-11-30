"""Baseline/control arms (spec §2): registry entries, continuation-stream variants (B09, B11, B12a/b, B13), the
flip/elastic augmentation extensions, 2D Felzenszwalb, and arm updates for B04c and B08a.

Stream tests use small synthetic prepared scans (block anatomy, block region maps) and a small fork index;
the update tests build the synthetic DICOM fixture of test_pipeline."""
import copy
import io
import json

import numpy as np
import pytest
import torch

from cleanroom import arms
from cleanroom.arms import hooks
from cleanroom.data import augment, augment_ext, manifest as mf, streams as st
from cleanroom.data.supervoxel2d import felzenszwalb2d, plane_pools, region_map2d
from cleanroom.data.supervoxel3d import contiguous_runs, ssl_pairs

NEW = ["B02a", "B02b", "B03", "B04a", "B04b", "B04c", "B05", "B06", "B07", "B08a", "B08b", "B09", "B10", "B11",
       "B12a", "B12b", "B13"]
N, FORK, Z = 48, 24, 8


# ---------------------------------------------------------------------------------------------- registry
def test_new_arms_resolve():
    table = arms.all_arms()
    for a in NEW:
        rec = arms.resolve(a)
        assert rec["kind"] == "train" and rec["comparators"] and all(c in table for c in rec["comparators"])
        assert set(rec["switches"]) == set(arms.DEFAULTS)
        if rec["switches"]["stream"] != "default":
            assert rec["switches"]["stream"] in hooks.STREAMS
    sw = {a: arms.resolve(a)["switches"] for a in NEW}
    assert sw["B02a"]["loss.ce_w"] == 1.25 and sw["B02b"]["loss.ce_w"] == 2.0
    assert sw["B04c"]["loss.ce"] == "ssl_weighted" and sw["B04c"]["loss.reverse_alignment"]
    assert sw["B04a"]["loss.reverse_alignment"] is False and sw["B04b"]["loss.ce"] == "plain"
    assert len({arms.digest(arms.resolve(a)) for a in NEW}) == len(NEW)


# ---------------------------------------------------------------------------------------------- fixture
def _patient(pid, gap=None):
    """Z x 256 x 256 block anatomy; right kidney on plane 5 (Setting-2 ineligible); `gap` = interior plane
    where liver, left kidney and spleen are all absent (a target-negative plane inside the span)."""
    rng = np.random.default_rng(pid)
    lab = np.zeros((Z, 256, 256), np.int64)
    lab[:, 30:110, 30:150] = 1
    lab[:, 150:200, 40:100] = 3
    lab[:, 150:200, 150:220] = 4
    lab[5, 40:80, 170:220] = 2
    if gap is not None:
        lab[gap][lab[gap] != 2] = 0
    img = 100.0 + 300 * (lab == 1) + 200 * (lab == 3) + 250 * (lab == 4) + 150 * (lab == 2)
    img = img + rng.normal(0, 5, img.shape)
    img[:, :16], img[:, 240:], img[:, :, :16], img[:, :, 240:] = 0, 0, 0, 0
    eligible = ~(lab == 2).reshape(Z, -1).any(1)
    img = ((img - img[eligible].mean()) / img[eligible].std()).astype(np.float32)
    regions = np.full((Z, 256, 256), -1, np.int32)
    blocks = np.zeros((256, 256), np.int32)
    for i in range(4):
        for j in range(4):
            blocks[16 + 56 * i:16 + 56 * (i + 1), 16 + 56 * j:16 + 56 * (j + 1)] = 1 + 4 * i + j
    regions[eligible] = blocks
    prep = {"image": img, "label": lab, "eligible": eligible, "z_pos": np.arange(Z) * 8.0, "spacing_eff": (1.5, 1.5)}
    return prep, regions, ssl_pairs(regions, contiguous_runs(eligible), 200)


@pytest.fixture(scope="module")
def fold():
    preps, regions, pools = {}, {}, {}
    for pid, gap in ((1, 2), (2, 3), (3, None), (5, 6)):
        preps[pid], regions[pid], pools[pid] = _patient(pid, gap)
    base, _ = mf.build(0, preps, pools, regions, N)
    assert mf.validate(base, preps, regions) == []
    return preps, regions, pools, base


def _regions2d(regions):
    """Per-plane 2D maps with a layout different from the 3D blocks (2 x 2 quadrants inside the body)."""
    out = {}
    for pid, r in regions.items():
        m = np.full(r.shape, -1, np.int32)
        q = np.zeros((256, 256), np.int32)
        q[16:128, 16:128], q[16:128, 128:240], q[128:240, 16:128], q[128:240, 128:240] = 11, 12, 13, 14
        for z in range(r.shape[0]):
            if (r[z] >= 0).any():
                m[z] = np.where(r[z] > 0, q, 0)
        out[pid] = m
    return out


def _dump(eps):
    return [json.dumps(e, sort_keys=True) for e in eps]


# ---------------------------------------------------------------------------------------------- B09
def test_b09_stream(fold):
    preps, regions, pools, base = fold
    r2d = _regions2d(regions)
    eps, rej, bad, summ = st.build_stream("B09", 0, base, preps, regions, pools, FORK, r2d)
    assert bad == [] and _dump(eps[:FORK]) == _dump(base[:FORK]) and summ["prefix_sha256"] == mf.digest(base[:FORK])
    assert [e["type"] for e in eps] == [e["type"] for e in base]
    n_ssl = 0
    pp, rp = st.with_inputs("B09", preps, regions, r2d)
    for b, e in zip(base[FORK:], eps[FORK:]):
        if b["type"] == "labeled":
            assert e == b
            continue
        n_ssl += 1
        pid = b["support"]["pid"]
        assert e["patient"] == pid and e["support"] == e["query"] == {"pid": st.alias(pid), "plane": e["support"]["plane"]}
        assert e["region"] in (11, 12, 13, 14) and preps[pid]["eligible"][e["support"]["plane"]]
        v = mf.episode_views(e, pp, rp)
        assert torch.equal(v["support"][1], torch.from_numpy((r2d[pid][e["support"]["plane"]] == e["region"]).astype(np.float32)))
        assert mf.ssl_admissible(e, pp, rp) is None
    assert n_ssl > 0 and summ["changed_slots"] == n_ssl
    again = st.build_stream("B09", 0, base, preps, regions, pools, FORK, r2d)[0]
    assert mf.digest(again) == mf.digest(eps)
    with pytest.raises(st.DesignError):           # no 2D inputs -> refuse rather than read the 3D map
        st.build_stream("B09", 0, base, preps, regions, pools, FORK)


# ---------------------------------------------------------------------------------------------- B11
def test_b11_stream(fold, monkeypatch):
    preps, regions, pools, base = fold
    neg = st.negative_pools(preps)
    assert neg[1] == {1: [2], 2: [3], 5: [6]} and 5 not in sum(neg[1].values(), [])
    monkeypatch.setattr(st, "P_NEG", 0.5)        # small n: make negatives frequent
    eps, rej, bad, summ = st.build_stream("B11", 0, base, preps, regions, pools, FORK)
    assert bad == [] and rej == [] and _dump(eps[:FORK]) == _dump(base[:FORK])
    assert [e["type"] for e in eps] == [e["type"] for e in base]
    assert summ["n_negative"] > 0
    for b, e in zip(base[FORK:], eps[FORK:]):
        if not e.get("negative"):
            assert e == b
            continue
        assert b["type"] == "labeled" and e["support"] == b["support"] and e["target"] == b["target"]
        assert e["aug"] == b["aug"] and e["query"]["pid"] != e["support"]["pid"]
        q = e["query"]
        assert q["plane"] in neg[e["target"]][q["pid"]] and preps[q["pid"]]["eligible"][q["plane"]]
        out = mf.materialize(e, preps, regions)
        assert not (out["query"][1] > 0).any() and (out["support"][1] > 0).any()
    # infeasible stratum: only one patient has negative planes -> its support slots have no disjoint query
    lone = {pid: copy.deepcopy(p) for pid, p in preps.items()}
    for pid in (2, 5):
        lone[pid] = _patient(pid, None)[0]
    with pytest.raises(st.DesignError):
        st.build_stream("B11", 0, base, lone, regions, pools, FORK)


# ---------------------------------------------------------------------------------------------- B13
def _trim_ends(prep):
    """Clear the seen organs on the first and last plane: those planes fall outside every target span."""
    p = copy.deepcopy(prep)
    for z in (0, Z - 1):
        p["label"][z][p["label"][z] != 2] = 0
    return p


def test_b13_stream(fold, monkeypatch):
    preps, regions, pools, _ = fold
    trimmed = {pid: (_trim_ends(p) if pid in (1, 2, 3) else p) for pid, p in preps.items()}
    base, _ = mf.build(0, trimmed, pools, regions, N)          # default manifest on the trimmed anatomy
    assert mf.validate(base, trimmed, regions) == []
    out = st.outside_pools(trimmed)
    for t in mf.SEEN:                              # patient 5 keeps full-height organs: no out-of-span pool
        assert out[t] == {1: [0, Z - 1], 2: [0, Z - 1], 3: [0, Z - 1]}
    assert st.outside_pools(preps) == {t: {} for t in mf.SEEN}
    monkeypatch.setattr(st, "P_NEG", 0.5)
    eps, rej, bad, summ = st.build_stream("B13", 0, base, trimmed, regions, pools, FORK)
    assert bad == [] and rej == [] and _dump(eps[:FORK]) == _dump(base[:FORK])
    assert [e["type"] for e in eps] == [e["type"] for e in base]
    assert summ["n_negative"] > 0 and sum(summ["negative_by_target"].values()) == summ["n_negative"]
    n_fb = 0
    for b, e in zip(base[FORK:], eps[FORK:]):
        if not e.get("negative"):
            assert e == b
            continue
        assert b["type"] == "labeled" and e["support"] == b["support"] and e["target"] == b["target"]
        assert e["aug"] == b["aug"] and e["query"]["pid"] != e["support"]["pid"]
        if e.get("b13_fallback"):
            n_fb += 1
            assert b["query"]["pid"] not in out[e["target"]]
        else:
            assert e["query"]["pid"] == b["query"]["pid"]
        assert e["query"]["plane"] in out[e["target"]][e["query"]["pid"]]
        o = mf.materialize(e, trimmed, regions)
        assert not (o["query"][1] > 0).any() and (o["support"][1] > 0).any()
    assert n_fb == summ["n_fallback"]
    again = st.build_stream("B13", 0, base, trimmed, regions, pools, FORK)[0]
    assert mf.digest(again) == mf.digest(eps)
    lone = {pid: (p if pid == 1 else preps[pid]) for pid, p in trimmed.items()}   # only patient 1 has a pool
    assert [e for e in base[FORK:] if e["type"] == "labeled" and e["support"]["pid"] == 1]
    monkeypatch.setattr(st, "P_NEG", 1.0)
    with pytest.raises(st.DesignError):                        # support patient 1, no other pool: refuse
        st.build_stream("B13", 0, base, lone, regions, pools, FORK)


def test_slice_split():
    from cleanroom.eval.ep2 import counts, slice_split
    gt = np.zeros((4, 8, 8), bool)
    gt[1, 2:4, 2:4] = True
    pred = np.zeros_like(gt)
    pred[0, :2, :2] = True                         # 4 FP on an absent slice
    pred[1, 2:4, 2:3] = True                       # 2 TP
    pred[1, 6, 6] = True                           # 1 FP on the present slice
    s, c = slice_split(pred, gt), counts(pred, gt)
    assert s["n_absent_slices"] == 3 and s["fp_absent"] == 4 and s["fp_present"] == 1
    assert s["fp_absent"] + s["fp_present"] == c["fp"] and s["absent_slices_with_fp"] == 1
    assert s["recall"] == 0.5


# ---------------------------------------------------------------------------------------------- B12
@pytest.mark.parametrize("name", ["B12a", "B12b"])
def test_b12_streams(fold, name):
    preps, regions, pools, base = fold
    eps, rej, bad, summ = st.build_stream(name, 0, base, preps, regions, pools, FORK)
    assert bad == [] and _dump(eps[:FORK]) == _dump(base[:FORK])
    assert summ["changed_slots"] == N - FORK
    for b, e in zip(base[FORK:], eps[FORK:]):
        assert {k: e[k] for k in ("type", "support", "query")} == {k: b[k] for k in ("type", "support", "query")}
        assert e["aug"]["gamma"] == b["aug"]["gamma"]
        if name == "B12a":
            assert "affine" not in e["aug"] and e["aug"]["flip"]["view"] == b["aug"]["affine"]["view"]
        else:
            assert e["aug"]["affine"] == b["aug"]["affine"] and e["aug"]["elastic"]["alpha"] == 10.0
        out = mf.materialize(e, preps, regions)
        for v in ("support", "query"):
            m = out[v][1]
            assert set(torch.unique(m).tolist()) <= {0.0, 1.0} and (m > 0).any()
    if name == "B12a":
        assert 0 < summ["flips_on"] < N - FORK


def test_flip_elastic_and_default_path():
    torch.manual_seed(0)
    img = torch.randn(256, 256)
    mask = torch.zeros(256, 256)
    mask[60:120, 30:90] = 1
    aff = {"view": "support", "zoom": 1.1, "rot_deg": 3.0, "tx": 2.0, "ty": -1.5}
    gam = {"view": "support", "g": 0.8}
    views = {"support": (img, mask), "query": (img, mask)}
    # default params take the unchanged path: same bytes as gamma then affine
    out = augment.apply(views, {"gamma": gam, "affine": aff})
    ref = augment.affine(augment.gamma(img.clone(), 0.8), mask, aff)
    assert torch.equal(out["support"][0], ref[0]) and torch.equal(out["support"][1], ref[1])
    assert torch.equal(out["query"][0], img)
    # elastic with zero displacement is exactly the affine
    z = augment_ext.warp(img, mask, aff, torch.zeros(2, 256, 256))
    a = augment.affine(img, mask, aff)
    assert torch.equal(z[0], a[0]) and torch.equal(z[1], a[1])
    # alpha = 0 in a full episode gives the default output
    el = augment.apply(views, {"gamma": gam, "affine": aff,
                               "elastic": {"view": "support", "sigma": 5.0, "alpha": 0.0, "key": [0, 104, 1, 0]}})
    assert torch.equal(el["support"][0], out["support"][0]) and torch.equal(el["support"][1], out["support"][1])
    # a real field is seeded, smooth, small, and keeps masks binary
    d1, d2 = augment_ext.elastic_field([0, 104, 1, 0], 256, 256, 5.0, 10.0), augment_ext.elastic_field([0, 104, 1, 0], 256, 256, 5.0, 10.0)
    assert torch.equal(d1, d2) and 0 < float(d1.abs().max()) < 10
    e = augment.apply(views, {"gamma": gam, "affine": aff,
                              "elastic": {"view": "support", "sigma": 5.0, "alpha": 10.0, "key": [0, 104, 1, 0]}})
    assert set(torch.unique(e["support"][1]).tolist()) == {0.0, 1.0} and not torch.equal(e["support"][0], out["support"][0])
    # flip: involution on image and mask, off is identity, gamma still applies
    f = augment.apply(views, {"gamma": gam, "flip": {"view": "support", "on": True}})
    assert torch.equal(f["support"][1], mask.flip(-1)) and torch.equal(f["support"][0], augment.gamma(img.clone(), 0.8).flip(-1))
    f0 = augment.apply(views, {"gamma": {"view": "query", "g": 1.0}, "flip": {"view": "support", "on": False}})
    assert torch.equal(f0["support"][0], img) and torch.equal(f0["support"][1], mask)
    with pytest.raises(ValueError):
        augment.apply(views, {"gamma": gam, "affine": aff, "shear": {}})


# ---------------------------------------------------------------------------------------------- 2D graph
def test_felzenszwalb2d():
    img = np.zeros((32, 32))
    img[:, 16:] = 1.0
    lab = felzenszwalb2d(img, scale=100, sigma=0, min_size=10)
    assert len(np.unique(lab)) == 2 and len(np.unique(lab[:, :16])) == 1 and lab[0, 0] != lab[0, 31]
    assert len(np.unique(felzenszwalb2d(img, scale=100, sigma=0, min_size=600))) == 1   # min_size merges
    noisy = img + np.random.default_rng(0).normal(0, 0.01, img.shape)
    assert len(np.unique(felzenszwalb2d(noisy, scale=100, sigma=0.8, min_size=40))) == 2
    assert np.array_equal(felzenszwalb2d(img * 7 + 3, sigma=0, min_size=10), felzenszwalb2d(img, sigma=0, min_size=10))
    with pytest.raises(ValueError):
        felzenszwalb2d(np.ones((8, 8)))
    vol = np.stack([img, img, img])
    r3 = np.full((3, 32, 32), -1, np.int32)
    r3[0], r3[2] = 5, 0
    r3[0, :, :2] = 0
    m = region_map2d(vol, np.array([True, False, True]), r3, scale=100, sigma=0, min_size=10)
    assert (m[1] == -1).all() and (m[2] == 0).all() and (m[0, :, :2] == 0).all() and (m[0, :, 2:] > 0).all()
    assert plane_pools(m, min_pixels=200) == {0: [int(m[0, 0, 2]), int(m[0, 0, 31])]}


# ---------------------------------------------------------------------------------------------- updates
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tp = pytest.importorskip("test_pipeline")
    pytest.importorskip("torchvision")
    root = tmp_path_factory.mktemp("raw_b")
    for pid in (1, 2, 3):
        tp.make_patient(str(root), pid)
    preps, regions, pools = tp._fold_inputs(str(root), [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 6)
    return preps, regions, eps


def _setup(arm_id, tiny):
    from cleanroom.models.arm_model import ArmModel
    from cleanroom.models.encoder import Encoder
    from cleanroom.train import loop
    preps, regions, eps = tiny
    torch.manual_seed(0)
    arm = arms.resolve(arm_id)
    model = ArmModel(Encoder(coco=False), arm["switches"]).train()
    opt = loop.make_optimizer(model.encoder)
    loop.add_head_groups(opt, model, arm["switches"])
    t = loop.Trainer(0, preps, regions, eps, "/tmp/unused", torch.device("cpu"), {"fold": 0})
    return arm, model, opt, t


def test_b04c_update(tiny):
    arm, model, opt, t = _setup("B04c", tiny)
    ep = next(e for e in tiny[2] if e["type"] == "labeled")
    before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    rec = t.update(model, opt, ep["id"], arm, {}, io.StringIO())
    assert {"loss_ce", "loss_rev"} <= set(rec) and np.isfinite(rec["loss_rev"]) and rec["loss_rev"] > 0
    assert abs(rec["loss_base"] - rec["loss_ce"] - rec["loss_rev"]) < 1e-4
    assert any(not torch.equal(before[k], v) for k, v in model.encoder.state_dict().items())


def test_b08a_update_keeps_bn_statistics(tiny):
    arm, model, opt, t = _setup("B08a", tiny)
    bns = [m for m in model.encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns and all(not m.training for m in bns)
    stats = [(m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked)) for m in bns]
    aff = [m.weight.detach().clone() for m in bns if m.weight is not None]
    ep = next(e for e in tiny[2] if e["type"] == "labeled")
    t.update(model, opt, ep["id"], arm, {}, io.StringIO())
    for m, (rm, rv, nb) in zip(bns, stats):
        assert torch.equal(m.running_mean, rm) and torch.equal(m.running_var, rv) and int(m.num_batches_tracked) == nb
    assert any(not torch.equal(m.weight, w) for m, w in zip([m for m in bns if m.weight is not None], aff))
