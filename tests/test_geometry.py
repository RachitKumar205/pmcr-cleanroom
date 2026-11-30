"""Spec §5 geometry/consistency arms and the T00 control: bank builders, losses, shams, BN preservation of
the S01 extra forward, registry resolution and end-to-end updates on the synthetic fixture."""
import copy
import io
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanroom import arms
from cleanroom.arms import geometry as garms
from cleanroom.arms import hooks
from cleanroom.arms.baseline import fg_ce
from cleanroom.data import manifest as mf
from cleanroom.models import geometry as geo
from cleanroom.models.arm_model import ArmModel, EpisodeContext
from cleanroom.models.encoder import Encoder
from cleanroom.train import loop
from test_pipeline import _fold_inputs, raw  # noqa: F401  (module fixture)


def t(x):
    return torch.tensor(x, dtype=torch.float32)


# ------------------------------------------------------------------------------------------ bank builders
def _block_mask(r0, r1, c0, c1):
    m = torch.zeros(256, 256)
    m[r0:r1, c0:c1] = 1
    return m


def test_hard_classes_and_alp_raw_counts():
    torch.manual_seed(0)
    feat = torch.randn(8, 32, 32)
    m = _block_mask(64, 128, 64, 128)                 # 8x8 FG cells, four aligned 4x4 windows
    assert int(geo.hard_fg(m).sum()) == 64
    half = _block_mask(0, 4, 0, 256)                  # occupancy exactly .5 in row 0 -> BG (<= .5)
    assert int(geo.hard_fg(half).sum()) == 0
    fg, bg = geo.alp_banks(feat, m)
    assert fg.shape[0] == 4 + 1 and bg.shape[0] == 64 - 4
    assert torch.allclose(fg.norm(dim=1), torch.ones(5))
    raw_fg, info = geo.build_bank("raw", feat, m, 1)
    assert raw_fg.shape[0] == 64 and info["pop"] == 64
    raw_bg, _ = geo.build_bank("raw", feat, m, 0)
    assert raw_bg.shape[0] == 1024 - 64
    mean, _ = geo.build_bank("mean", feat, m, 1)
    assert mean.shape[0] == 1


def test_sample_rows_exact_count_seeded():
    r1 = geo.sample_rows(64, 5, mf.rng_for(0, "arm", 11, 3))
    r2 = geo.sample_rows(64, 5, mf.rng_for(0, "arm", 11, 3))
    r3 = geo.sample_rows(64, 5, mf.rng_for(0, "arm", 11, 4))
    assert len(set(r1.tolist())) == 5 and np.array_equal(r1, r2) and not np.array_equal(r1, r3)
    assert np.all(np.diff(r1) > 0)
    with pytest.raises(geo.GeometryError):
        geo.sample_rows(4, 5, mf.rng_for(0, "arm", 11, 3))


def test_complete_linkage_cut_and_tie_order():
    a, b, c = [1, 0, 0], [0.6, 0.8, 0], [0.6, -0.8, 0]      # d(a,b) = d(a,c) = .4 exactly, d(b,c) = 1.28
    assert geo.complete_linkage(np.array([a, b, c], np.float32), cut=0.5) == [[0, 1], [2]]
    assert geo.complete_linkage(np.array([b, c, a], np.float32), cut=0.5) == [[0, 2], [1]]
    # inclusive cut at exactly the tied distance; strictly below keeps singletons
    d = float(np.float32(1) - np.float32(0.6))
    assert geo.complete_linkage(np.array([a, b], np.float32), cut=d) == [[0, 1]]
    assert geo.complete_linkage(np.array([a, b], np.float32), cut=d - 1e-6) == [[0], [1]]
    # complete (max) linkage: a chain does not merge through its far ends; duplicates merge at 0
    u = np.array([a, a, [0, 1, 0], [0, 0, 1]], np.float32)
    assert geo.complete_linkage(u) == [[0, 1], [2], [3]]


def _brute_assign(cost):
    n, k = cost.shape
    q, r = divmod(n, k)
    best, arg = np.inf, None
    for asg in itertools.product(range(k), repeat=n):
        cnt = np.bincount(asg, minlength=k)
        if cnt.min() < q or cnt.max() > q + (1 if r else 0):
            continue
        v = cost[np.arange(n), asg].sum()
        if v < best - 1e-12:
            best, arg = v, asg
    return best, arg


@pytest.mark.parametrize("n,seed", [(4, 0), (6, 1), (7, 2), (8, 3), (7, 4)])
def test_capacitated_assign_is_exact(n, seed):
    rng = np.random.default_rng(seed)
    cost = rng.random((n, 4)) * 2
    asg = geo.capacitated_assign(cost)
    cnt = np.bincount(asg, minlength=4)
    assert cnt.min() == n // 4 and cnt.max() == math.ceil(n / 4) and cnt.sum() == n
    best, _ = _brute_assign(cost)
    assert np.isclose(cost[np.arange(n), asg].sum(), best)


def test_balanced_spherical_capacities_determinism_and_n4():
    rng = np.random.default_rng(0)
    u = rng.normal(size=(10, 6))
    m1, c1 = geo.balanced_spherical(u)
    m2, c2 = geo.balanced_spherical(u)
    assert m1 == m2 and np.array_equal(c1, c2)
    assert sorted(len(m) for m in m1) == [2, 2, 3, 3]
    assert sorted(sum(m1, [])) == list(range(10))
    assert np.allclose(np.linalg.norm(c1, axis=1), 1)
    m4, _ = geo.balanced_spherical(u[:4])
    assert sorted(len(m) for m in m4) == [1, 1, 1, 1]
    with pytest.raises(geo.GeometryError):
        geo.balanced_spherical(u[:3])
    # four well-separated clumps are recovered
    base = np.eye(6)[:4]
    pts = np.concatenate([base + 0.01 * rng.normal(size=(4, 6)) for _ in range(3)])
    mem, _ = geo.balanced_spherical(pts)
    assert sorted(sorted(i % 4 for i in m) for m in mem) == [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]


def test_cluster_and_balanced_banks_from_features():
    torch.manual_seed(1)
    feat = torch.randn(8, 32, 32)
    m = _block_mask(64, 128, 64, 128)
    cb, info = geo.build_bank("cluster", feat, m, 1)
    assert cb.shape[0] == info["n"] and 1 <= info["n"] <= 64
    bb, info = geo.build_bank("balanced4", feat, m, 0)
    assert bb.shape == (4, 8) and info["pop"] == 960
    tiny = _block_mask(0, 16, 0, 8)                    # one hard FG cell
    with pytest.raises(geo.GeometryError):
        geo.build_bank("balanced4", feat, tiny, 1)
    # live means: gradient reaches the support features, memberships fixed
    f = feat.clone().requires_grad_(True)
    lb, _ = geo.build_bank("balanced4", f, m, 1, live=True)
    lb.sum().backward()
    assert f.grad is not None and f.grad.abs().sum() > 0
    db, _ = geo.build_bank("balanced4", f, m, 1)
    assert not db.requires_grad and torch.allclose(db, lb.detach())


# ------------------------------------------------------------------------------------------ losses
def test_losses_hand_values():
    e0, e1 = t([[1, 0]]), t([[0, 1]])
    assert float(geo.compactness(e0, t([[1, 0], [0, 1]]))) == 0
    assert math.isclose(float(geo.compactness(e1, t([[1, 0]]))), 2.0)
    bbg = t([[0.9, math.sqrt(1 - 0.81)]])
    assert math.isclose(float(geo.fg_margin(e0, t([[1, 0]]), bbg)), 0.1, abs_tol=1e-6)
    assert float(geo.fg_margin(e0, t([[1, 0]]), e1)) == 0
    # FG site fine (m1 = 1), BG site sits on the FG anchor (m0 = -1): (0 + 1.2) / 2
    assert math.isclose(float(geo.sym_margin(e0, e0, t([[1, 0]]), e1)), 0.6, abs_tol=1e-6)
    # mean attraction: FG sites at distance 0 and 2, BG at 0 -> (1 + 0) / 2
    assert math.isclose(float(geo.mean_attraction(t([[1, 0], [0, 1]]), e1, t([[1, 0]]), e1)), 0.5)


def test_neighbour_attraction_weights():
    z = t([[1, 0]])
    w = t([[1, 0], [0, 1]])
    rq = t([[0.5, 0.5]])
    rs = t([[0.5, 0.5], [0.5, 0.6]])                    # second row one sigma away
    p2 = math.exp(-0.5)
    want = (p2 / (1 + p2)) * 2.0                        # first row distance 0, second distance 2
    assert math.isclose(float(geo.neighbour_attraction_class(z, rq, w, rs)), want, rel_tol=1e-5)
    # equidistant rows -> plain average
    rs_eq = t([[0.4, 0.5], [0.6, 0.5]])
    assert math.isclose(float(geo.neighbour_attraction_class(z, rq, w, rs_eq)), 1.0, rel_tol=1e-5)
    c = geo.site_coords()
    assert c.shape == (1024, 2) and math.isclose(float(c[0, 0]), 0.5 / 32) and math.isclose(float(c[1, 1]), 1.5 / 32)


def test_consistency_and_sham_roll():
    anchors = t([[1, 0], [0, 1], [0.6, 0.8]])
    z = t([[1, 0], [0, 1]])
    ref = z @ anchors.t()
    assert float(geo.consistency(z, anchors, ref)) == 0
    assert math.isclose(float(geo.consistency(z, anchors, torch.zeros_like(ref))), float((ref ** 2).mean()))
    rolled, changed, per = geo.roll_reference(ref, (1, 2))
    assert changed and per == [False, True]
    assert torch.equal(rolled[:, 0], ref[:, 0]) and torch.equal(rolled[:, 1], ref[:, 2])
    _, changed, per = geo.roll_reference(ref[:, :2], (1, 1))      # one anchor per class: identity
    assert not changed and per == [False, False]


def test_views_seeds_and_shift_pairs():
    g = geo.s01_gamma(0, 17)
    rng = np.random.default_rng(np.random.SeedSequence(2024, spawn_key=(0, 7, 17)))
    assert g == geo.GAMMAS[int(rng.integers(2))] and g in (0.7, 1.3)
    assert {geo.s01_gamma(0, i) for i in range(40)} == {0.7, 1.3}
    assert {geo.s02_shift(1, i) for i in range(60)} == set(geo.SHIFTS)
    img = torch.arange(16.0).reshape(4, 4)
    sh = geo.translate(img, 1, 0)
    assert torch.equal(sh[1:], img[:-1]) and torch.equal(sh[0], torch.zeros(4))
    assert torch.equal(geo.translate(img, 0, -1)[:, :3], img[:, 1:])
    new, orig = geo.shift_pairs(8, 0)
    assert new.numel() == 31 * 32 and int(new[0]) == 32 and int(orig[0]) == 0
    new, orig = geo.shift_pairs(0, -8)
    assert new.numel() == 31 * 32 and int(new[0]) == 0 and int(orig[0]) == 1


# ------------------------------------------------------------------------------------------ toy contexts
class _ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 8, stride=8)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return torch.relu(self.bn(self.conv(x)))


class _Holder:
    def __init__(self, enc):
        self.encoder = enc


def _toy_ctx(ep_type="labeled", seed=0, sw=None):
    torch.manual_seed(seed)
    enc = _ToyEncoder().train()
    s_img, q_img = torch.randn(256, 256), torch.randn(256, 256)
    s_mask, q_mask = _block_mask(64, 160, 64, 160), _block_mask(80, 176, 72, 168)
    ctx = EpisodeContext({"id": 5, "type": ep_type, "target": 1}, 5, 0, "toy", sw or dict(arms.DEFAULTS))
    feats = enc(torch.stack([s_img[None].expand(3, 256, 256), q_img[None].expand(3, 256, 256)]))
    ctx.s_img, ctx.q_img, ctx.s_mask, ctx.q_mask = s_img, q_img, s_mask, q_mask
    ctx.fs_raw, ctx.fq_raw = feats[0], feats[1]
    ctx.fs, ctx.fq = ctx.fs_raw, ctx.fq_raw
    from cleanroom.models.alp import alp_logits
    ctx.logits = alp_logits(ctx.fq, ctx.fs, s_mask, 4)
    ctx.model = _Holder(enc)
    return ctx, enc


def _bn(enc):
    return {n: b.clone() for n, b in enc.named_buffers()}


@pytest.mark.parametrize("view", ["gamma", "shift"])
@pytest.mark.parametrize("sham", [False, True])
def test_consistency_aux_preserves_bn_and_trains(view, sham):
    ctx, enc = _toy_ctx()
    before = _bn(enc)
    loss = hooks.AUX["context_consistency"](ctx, {"view": view, "sham": sham})
    after = _bn(enc)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert loss is not None and float(loss.detach()) > 0
    loss.backward()
    assert enc.conv.weight.grad is not None and enc.conv.weight.grad.abs().sum() > 0
    if sham:
        assert ctx.telemetry["sham_ref_changed"] == 1
    # the guard matters: an unguarded train-mode forward of the same batch moves the running stats
    enc(torch.randn(2, 3, 256, 256))
    assert not torch.equal(_bn(enc)["bn.running_mean"], after["bn.running_mean"])


def test_sham_identity_is_reported_and_inactive(monkeypatch):
    ctx, _ = _toy_ctx()
    one = geo.unit(torch.randn(1, 8))
    monkeypatch.setattr(geo, "alp_banks", lambda *a, **k: (one, one.clone()))
    assert hooks.AUX["context_consistency"](ctx, {"view": "gamma", "sham": True}) is None
    assert ctx.telemetry["sham_ref_changed"] == 0 and "geo_invalid" in ctx.telemetry


@pytest.mark.parametrize("arm_id", ["G01", "G02", "G03", "G04", "G04r", "G05", "G05r", "G06a", "G06b",
                                    "G06c", "G07a", "G07b", "G07c", "G08a", "G08b", "G09a", "G09b"])
def test_geometry_aux_every_arm(arm_id):
    ctx, enc = _toy_ctx()
    term = arms.resolve(arm_id)["switches"]["aux"][0]
    loss = hooks.AUX[term["name"]](ctx, term["params"])
    assert loss is not None and torch.isfinite(loss) and loss.requires_grad, ctx.telemetry
    tel = ctx.telemetry
    assert tel["geo_n_fg_anchor"] > 0 and "geo_margin_fg" in tel and "fn_px" in tel
    loss.backward()
    assert enc.conv.weight.grad is not None
    if arm_id == "G03":
        assert tel["geo_n_fg_anchor"] == geo.alp_banks(ctx.fs_raw.detach(), ctx.s_mask)[0].shape[0]
    if arm_id == "G05r":
        assert tel["geo_n_fg_anchor"] == 4


def test_geometry_detached_vs_live_support():
    ctx, _ = _toy_ctx()
    ctx.fs_raw.retain_grad()
    hooks.AUX["geometry"](ctx, {"loss": "compact", "bank": "alp"}).backward()
    assert ctx.fs_raw.grad is None
    ctx, enc = _toy_ctx()
    ctx.fs_raw.retain_grad()
    hooks.AUX["geometry"](ctx, {"loss": "compact", "bank": "alp", "live": True}).backward()
    assert ctx.fs_raw.grad is not None and ctx.fs_raw.grad.abs().sum() > 0


def test_geometry_invalid_episode_returns_none():
    ctx, _ = _toy_ctx()
    ctx.q_mask = torch.zeros(256, 256)
    assert hooks.AUX["geometry"](ctx, {"loss": "compact", "bank": "alp"}) is None
    assert "no query FG" in ctx.telemetry["geo_invalid"]
    ctx, _ = _toy_ctx()
    ctx.s_mask = _block_mask(0, 16, 0, 8) + _block_mask(64, 66, 64, 160)   # one hard FG cell, thin strip
    assert hooks.AUX["geometry"](ctx, {"loss": "compact", "bank": "balanced4"}) is None
    assert "N >= 4" in ctx.telemetry["geo_invalid"]


def test_t00_labeled_only():
    ctx, _ = _toy_ctx("labeled")
    assert torch.equal(hooks.AUX["fg_ce_labeled"](ctx, {}), fg_ce(ctx, {}))
    ctx, _ = _toy_ctx("ssl")
    assert hooks.AUX["fg_ce_labeled"](ctx, {}) is None


def test_g10_scorer_and_training_ce():
    ctx, enc = _toy_ctx()
    lg = hooks.SCORERS["g05_centers"](ctx.fq.detach(), ctx.fs.detach(), ctx.s_mask, 2, "occupancy", {})
    assert lg.shape == (2, 256, 256) and torch.isfinite(lg).all()
    l = hooks.CE["g10_clustered"](ctx.logits, ctx.q_mask, ctx, {})
    l.backward()
    assert enc.conv.weight.grad is not None and ctx.extra["g10_logits"].shape == (2, 256, 256)
    with pytest.raises(geo.GeometryError):
        hooks.SCORERS["g05_centers"](ctx.fq, ctx.fs, _block_mask(0, 16, 0, 8), 2, "occupancy", {})


def test_compose_bank_counts():
    u1, u2 = geo.unit(torch.randn(10, 8)), geo.unit(torch.randn(6, 8))
    b = geo.compose_bank([u1, u2], [3, 2], mf.rng_for(0, "arm", 1))
    assert b.shape == (5, 8)


# ------------------------------------------------------------------------------------------ registry
def test_every_geometry_arm_resolves():
    kinds = {}
    for arm_id in garms.ARMS:
        rec = arms.resolve(arm_id)
        kinds.setdefault(rec["kind"], []).append(arm_id)
        if rec["kind"] == "deferred":
            assert rec["reason"] and rec["launchable"] is False
        if rec["kind"] == "frozen":
            assert rec["parent"] == "B00"
        for c in rec["comparators"]:
            arms.resolve(c)
    assert set(kinds["frozen"]) == {"G10", "G11", "G11f"}
    assert "T00" in kinds["train"] and "T01" in kinds["deferred"] and "G08c" in kinds["deferred"]
    want_t = {f"T{i:02d}" for i in range(15)} - {"T06", "T08"} | {"T06a", "T06b", "T08a", "T08b"}
    assert want_t <= set(garms.ARMS)
    assert {"N01", "N02", "N03", "V01", "V02", "V03", "V04", "V05", "V06"} <= set(garms.ARMS)


# ------------------------------------------------------------------------------------------ end-to-end
@pytest.fixture(scope="module")
def fold_eps(raw):  # noqa: F811
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 6)
    return preps, regions, eps


def _update(fold_eps, arm_id, enc):
    preps, regions, eps = fold_eps
    ep = next(e for e in eps if e["type"] == "labeled")
    arm = arms.resolve(arm_id)
    model = ArmModel(enc, arm["switches"]).train()
    opt = loop.make_optimizer(model.encoder)
    loop.add_head_groups(opt, model, arm["switches"])
    tr = loop.Trainer(0, preps, regions, eps, "/tmp/unused", torch.device("cpu"), {"fold": 0})
    cal = {0: {"floor": 0.0}} if arm["switches"]["aux"] else {}
    return tr.update(model, opt, ep["id"], arm, cal, io.StringIO()), model


def test_end_to_end_g01_s01_update(fold_eps):
    torch.manual_seed(0)
    enc0 = Encoder(coco=False).train()
    rec_b, m_b = _update(fold_eps, "B00", copy.deepcopy(enc0))
    rec_g, _ = _update(fold_eps, "G01", copy.deepcopy(enc0))
    assert rec_g["lam"] > 0 and rec_g["geo_n_fg_anchor"] > 0 and "geo_dist_fg" in rec_g
    rec_s, m_s = _update(fold_eps, "S01", copy.deepcopy(enc0))
    assert rec_s["lam"] > 0 and rec_s["s_gamma"] in (0.7, 1.3)
    # the extra S01 forward leaves BN running statistics exactly as a plain update leaves them
    bb, bs = dict(m_b.encoder.named_buffers()), dict(m_s.encoder.named_buffers())
    assert all(torch.equal(bb[k], bs[k]) for k in bb)
