"""CRR head (spec §4): centroid count and seed order, memory write/read policy, graph masking, gate scale,
feature paths, gradient flow, arm registry and one end-to-end C01 update."""
import io

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanroom import arms
from cleanroom.arms import crr as crr_arms
from cleanroom.models import crr as C
from cleanroom.models.arm_model import EpisodeContext
from test_pipeline import raw  # noqa: F401  (module fixture)

SMALL = {"dim": 16, "d_s": 8}


def _ctx(kind="labeled", target=1, step=0, training=True, mask=None):
    ep = {"type": kind, "target": target} if kind == "labeled" else {"type": "ssl"}
    ctx = EpisodeContext(ep, step, 0, "C01", arms.DEFAULTS, training=training)
    if mask is None:
        mask = torch.zeros(256, 256)
        mask[40:120, 60:150] = 1
    ctx.s_mask = mask
    return ctx


def _feats(seed=0, D=16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(D, 32, 32, generator=g), torch.randn(D, 32, 32, generator=g)


def _head(seed=7, **params):
    torch.manual_seed(seed)
    return C.CRR({**SMALL, **params}, seed).train()


def _step(h, ctx, fs=None, fq=None):
    if fs is None:
        fs, fq = _feats()
    out = h(fs, fq, ctx)
    h.after_update(ctx)
    return out


# ---------------------------------------------------------------------- centroids
def test_centroid_count_rule():
    assert C.centroid_count(79, 5) == 1                 # max(1, floor(79/80)) = 1
    assert C.centroid_count(800, 20) == 10
    assert C.centroid_count(10_000, 3) == 3            # capped by N
    assert C.centroid_count(400, 30) == 5
    assert C.centroid_count(10_000, 30, "feature") == 1   # floor(30/80) -> max(1, 0)
    assert C.centroid_count(10_000, 30, "fixed1") == 1
    for a, n in ((0, 4), (100, 0)):
        with pytest.raises(C.CRRError):
            C.centroid_count(a, n)


def test_seed_order_ties_row_major():
    coords = [(0, 0), (0, 1), (1, 0), (1, 1)]          # all equidistant from the mean
    assert C.seed_order(coords, 4) == [0, 3, 1, 2]
    line = [(0, c) for c in range(5)]                  # mean at column 2, then extremes
    assert C.seed_order(line, 3) == [2, 0, 4]


def test_support_centroids_count_and_soft_updates():
    fs = torch.zeros(4, 32, 32)
    fs[0, :, :16], fs[1, :, 16:] = 5.0, 5.0             # well separated: d^2 = 50
    m = torch.zeros(256, 256)
    m[64:128, 0:256] = 1                               # 8 rows x 32 cols of cells, A = 16384
    p = {**C.DEFAULT_PARAMS, "dim": 4}
    cents, info = C.support_centroids(fs, m, p)
    assert (info["A"], info["N"], info["n"]) == (16384, 256, 10)
    # two feature clusters: every centroid converges onto one of them
    d = torch.cdist(cents, torch.tensor([[5., 0, 0, 0], [0, 5., 0, 0]])).min(1).values
    assert float(d.max()) < 1e-3
    pooled, pinfo = C.support_centroids(fs, m, {**p, "centroids": "pooled"})
    assert pooled.shape == (1, 4) and pinfo["n"] == 1
    with pytest.raises(C.CRRError):
        C.support_centroids(fs, torch.zeros(256, 256), p)
    m1 = torch.zeros(256, 256)
    m1[0, 0] = 1                                       # occupancy > 0 selects, bilinear > .5 does not
    assert C.support_centroids(fs, m1, p)[1]["n"] == 1
    with pytest.raises(C.CRRError):
        C.support_centroids(fs, m1, {**p, "selector": "bilinear_hard"})


# ---------------------------------------------------------------------- memory
def test_memory_write_policy_and_read_masking():
    h = _head()
    _step(h, _ctx("ssl", step=0))
    assert not h.mem_valid.any(), "SSL never writes"
    _step(h, _ctx("labeled", 1, step=1))
    assert h.mem_valid[1].all() and int(h.mem_writes[1]) == 1 and h.mem_valid.sum() == 5
    first = h.mem[1].clone()
    _step(h, _ctx("labeled", 1, step=2), *_feats(3))
    assert h.mem_valid[1].all() and int(h.mem_writes[1]) == 2
    changed = (h.mem[1] != first).any(1)
    assert 0 < int(changed.sum()) <= 5
    _step(h, _ctx("labeled", 2, step=3))                # unseen class: denied, row stays masked
    assert not h.mem_valid[2].any() and int(h.mem_denied) == 1
    _step(h, _ctx("labeled", 3, step=4))
    rm = h.read_mask(1)
    assert not rm[1].any() and rm[3].all() and not rm[2].any()
    assert h.read_mask(-1)[1].all()                    # SSL reads seen rows
    off = _head(memory="off")
    off.load_state_dict(h.state_dict())
    assert not off.read_mask(-1).any()


def test_memory_writes_deterministic_and_eval_does_not_mutate():
    a, b = _head(seed=5), _head(seed=5)
    for h in (a, b):
        for s in range(4):
            _step(h, _ctx("labeled", (1, 3, 4, 1)[s], step=s))
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]), k
    before = {k: v.clone() for k, v in a.state_dict().items()}
    a.eval()
    with torch.no_grad():
        _step(a, _ctx("labeled", 2, step=None, training=False))
        _step(a, _ctx("labeled", 1, step=None, training=False))
    for k, v in a.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_frozen_memory_refuses_pristine_bank():
    h = _head(memory="frozen")
    with pytest.raises(C.CRRError):
        h(*_feats(), _ctx())


# ---------------------------------------------------------------------- graph and gate
def test_graph_masks_invalid_nodes():
    h = _head()
    fs, fq = _feats()
    cents, _ = C.support_centroids(fs, _ctx().s_mask, h.p)
    h.mem[5] = 1e3                                     # garbage in never-written (invalid) slots
    B, valid, _ = h.bag(cents, fq, 1)
    Bp, _ = h.graph(B, valid, _ctx())
    assert valid.shape[0] == h.n_nodes == 10 + 16 + 80
    assert torch.all(Bp[~valid] == 0) and int(valid.sum()) == cents.shape[0] + 16
    h2 = _head()
    B2, _, _ = h2.bag(cents, fq, 1)
    assert torch.equal(B, B2)
    sh = _head(graph="shuffle")
    sh.load_state_dict(h.state_dict())
    Bs, info = sh.graph(B, valid, _ctx())
    assert torch.all(Bs[~valid] == 0) and info["shuffle_moved"] > 0
    assert torch.equal(Bs, sh.graph(B, valid, _ctx())[0])     # frozen per-episode permutation
    assert torch.equal(_head(graph="bypass").graph(B, valid, _ctx())[0], B)


@pytest.mark.parametrize("norm,axis,size", [("tap", -1, 9), ("out", 0, 16), ("in", 1, 16)])
def test_gate_scale(norm, axis, size):
    h = _head(norm=norm)
    Bp = torch.randn(h.n_nodes, 16)
    A = h.gate(Bp)
    assert A.shape == (16, 16, 9)
    assert torch.allclose(A.sum(axis), torch.full_like(A.sum(axis), float(size)), atol=1e-4)
    assert float(A.detach().std()) > 0                          # nonconstant operator
    if norm == "tap":
        assert torch.allclose(_head(rescale=False).gate(Bp).sum(-1), torch.ones(16, 16), atol=1e-5)
    joint = _head(norm="joint").gate(Bp)
    assert torch.allclose(joint.sum((0, 1)), torch.full((9,), 256.0), atol=1e-2)


def test_paths_residual_replacement_static():
    fs, fq = _feats()
    res, rep, sq = _head(), _head(path="replace"), _head(path="support_query")
    rep.load_state_dict(res.state_dict())
    sq.load_state_dict(res.state_dict())
    fs1, fq1 = res(fs, fq, _ctx())
    fs2, fq2 = rep(fs, fq, _ctx())
    fs3, fq3 = sq(fs, fq, _ctx())
    assert torch.equal(fs1, fs) and torch.equal(fs2, fs) and not torch.equal(fs3, fs)
    assert torch.allclose(fq1 - fq, fq2, atol=1e-6)    # residual = identity + replacement output
    assert torch.allclose(fq3, fq1, atol=1e-6)         # same episode kernel on the query
    st = _head(kernel_mode="static")
    st.load_state_dict(res.state_dict())
    _, fq4 = st(fs, fq, _ctx())
    ref = F.conv2d(fq[None], st.K.reshape(16, 16, 3, 3), st.bias, padding=1)[0]
    assert torch.allclose(fq4, fq + ref, atol=1e-5)    # x9 static = ungated base kernel
    g = _head(gain=0.5)
    g.load_state_dict(res.state_dict())
    assert torch.allclose(g(fs, fq, _ctx())[1] - fq, 0.5 * (fq1 - fq), atol=1e-6)
    _, fqd = _head(kernel_mode="static", init="dirac", path="replace")(fs, fq, _ctx())
    assert torch.allclose(fqd, fq, atol=1e-6)          # Dirac identity under the ungated kernel


def test_readouts_do_not_change_shapes_and_refuse_training():
    fs, fq = _feats()
    h = _head(path="support_query")
    sd = h.state_dict()
    for ro in ("bypass", "static", "bypass_query", "static_query", "native"):
        r = _head(path="support_query", readout=ro)
        r.load_state_dict(sd)
        r.eval()
        with torch.no_grad():
            fs_r, fq_r = r(fs, fq, _ctx(training=False))
        if ro == "bypass":
            assert torch.equal(fs_r, fs) and torch.equal(fq_r, fq)
        if ro == "bypass_query":
            assert torch.equal(fq_r, fq) and not torch.equal(fs_r, fs)
        if ro != "native":
            with pytest.raises(C.CRRError):
                r.train()(fs, fq, _ctx())


def test_gradients_reach_kernel_graph_and_support():
    h = _head()
    _step(h, _ctx("labeled", 3, step=0))               # one valid memory row for the read
    fs, fq = _feats()
    fs.requires_grad_(True)
    _, out = h(fs, fq, _ctx("labeled", 1, step=1))
    out.square().sum().backward()
    for name in ("K", "bias", "W1.weight", "W2.weight", "Wg.weight", "Wc.weight", "T1.weight", "T2.weight",
                 "qmap.weight"):
        g = dict(h.named_parameters())[name].grad
        assert g is not None and float(g.abs().sum()) > 0, name
    assert float(fs.grad.abs().sum()) > 0              # live support centroids
    assert {id(p) for p in h.param_groups()["crr_graph"]} == {id(h.W1.weight), id(h.W2.weight), id(h.Wg.weight)}


def test_transformer_variant():
    h = _head(op="transformer")
    fs, fq = _feats()
    fs2, fq2 = h(fs, fq, _ctx())
    assert torch.equal(fs2, fs) and fq2.shape == fq.shape
    fq2.sum().backward()
    assert h.attn.in_proj_weight.grad is not None and h.W1.weight.grad is not None
    with pytest.raises(ValueError):
        C.CRR({"op": "transformer", "path": "support_query"}, 0)


# ---------------------------------------------------------------------- registry
def test_every_crr_arm_resolves_and_builds():
    from cleanroom.arms import hooks
    ids = list(crr_arms.ARMS)
    assert {"C01", "C02", "C03", "C04", "C05", "C06", "C07", "CR10", "CR06-frozen"} <= set(ids)
    shapes = {}
    for aid in ids:
        rec = arms.resolve(aid)
        assert rec["kind"] in ("train", "frozen", "deferred")
        if rec["kind"] == "frozen":
            assert rec["parent"] in crr_arms.ARMS
        if rec["kind"] == "deferred":
            assert rec["reason"]
        hd = rec["switches"]["head"]
        if hd is not None:
            h = hooks.HEADS[hd["name"]](hd["params"], 1)
            shapes[aid] = {k: tuple(v.shape) for k, v in h.state_dict().items()}
    for aid in ids:
        rec = arms.resolve(aid)
        if rec["kind"] == "frozen":
            assert shapes[aid] == shapes[rec["parent"]], aid
    assert arms.resolve("C01")["switches"]["head"] == {"name": "crr", "params": {}}
    assert arms.resolve("C03")["switches"]["head"]["params"] == {"path": "support_query"}
    assert arms.resolve("C05")["switches"]["head"]["params"] == {"path": "replace"}


# ---------------------------------------------------------------------- end to end
def test_trainer_update_c01(raw):  # noqa: F811
    from cleanroom.data import manifest as mf
    from cleanroom.models.arm_model import ArmModel
    from cleanroom.models.encoder import Encoder
    from cleanroom.train import loop
    from test_pipeline import _fold_inputs
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 6)
    arm = arms.resolve("C01")
    model = ArmModel(Encoder(coco=False), arm["switches"], head_seed=11).train()
    opt = loop.make_optimizer(model.encoder)
    loop.add_head_groups(opt, model, arm["switches"])
    assert [g.get("name") for g in opt.param_groups] == [None, "crr_graph", "head"]
    t = loop.Trainer(0, preps, regions, eps, "/tmp/unused", torch.device("cpu"), {"fold": 0})
    k0 = model.head.K.detach().clone()
    lab = next(e for e in eps if e["type"] == "labeled")
    rec = t.update(model, opt, lab["id"], arm, {}, io.StringIO())
    assert rec["crr_write"] == "first" and model.head.mem_valid[lab["target"]].all()
    assert not torch.equal(model.head.K.detach(), k0) and np.isfinite(rec["loss_base"])
    ssl = [e for e in eps if e["type"] == "ssl"]
    if ssl:
        n_valid = int(model.head.mem_valid.sum())
        rec = t.update(model, opt, ssl[0]["id"], arm, {}, io.StringIO())
        assert rec["crr_write"] == "ssl_no_write" and int(model.head.mem_valid.sum()) == n_valid



def test_cr06_frozen_clones_c01_and_never_writes(raw, tmp_path, monkeypatch):  # noqa: F811
    import copy
    import json
    import os
    from cleanroom.data import manifest as mf
    from cleanroom.models.encoder import Encoder
    from cleanroom.train import loop
    from test_pipeline import _fold_inputs
    base_n = 2
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 12)
    lab = [e["id"] for e in eps if e["type"] == "labeled" and e["id"] >= base_n]
    if len(lab) < 2:
        pytest.skip("synthetic stream has too few labeled episodes after the fork")
    at = lab[0] + 1                       # the C01 prefix acquires a bank row before the clone
    stop = max(lab[1] + 1, at + 1)        # a labeled episode follows the clone point
    monkeypatch.setattr(loop, "BASE_UPDATES", base_n)
    monkeypatch.setattr(loop, "CONT_UPDATES", stop - base_n)
    monkeypatch.setattr(loop, "CKPT_EVERY", 1)
    monkeypatch.setattr(loop, "Encoder", lambda coco=True: Encoder(coco=False))
    monkeypatch.setitem(crr_arms.ARMS["CR06-frozen"], "clone", {"parent": "C01", "at": at})
    t = loop.Trainer(0, preps, regions, eps[:stop], str(tmp_path), torch.device("cpu"), {"fold": 0})
    t.run_base(log_every=0)
    base = os.path.join(tmp_path, f"base/step{base_n:05d}.pth")
    t.run_arm("C01", base, log_every=0)
    src = torch.load(os.path.join(tmp_path, f"C01/step{at:05d}.pth"), weights_only=False)
    assert bool(src["head"]["mem_valid"].any())

    seen = {}
    orig = loop.Trainer._loop

    def spy(self, arm, model, opt, start, stop_, cal, log_every):
        seen.update(start=start, enc={k: v.clone() for k, v in model.encoder.state_dict().items()},
                    head={k: v.clone() for k, v in model.head.state_dict().items()},
                    opt=copy.deepcopy(opt.state_dict()))       # state_dict holds live momentum tensors
        return orig(self, arm, model, opt, start, stop_, cal, log_every)

    monkeypatch.setattr(loop.Trainer, "_loop", spy)
    t.run_arm("CR06-frozen", base, log_every=0)
    assert seen["start"] == at
    for k, v in src["model"].items():
        assert torch.equal(seen["enc"][k], v), k
    for k, v in src["head"].items():
        assert torch.equal(seen["head"][k], v), k
    assert len(seen["opt"]["param_groups"]) == len(src["opt"]["param_groups"]) == 3
    for pid, st in src["opt"]["state"].items():
        assert torch.equal(seen["opt"]["state"][pid]["momentum_buffer"], st["momentum_buffer"])
    rec = json.load(open(os.path.join(tmp_path, "CR06-frozen_record.json")))
    assert rec["clone_source"]["arm"] == "C01" and rec["clone_source"]["step"] == at

    end = torch.load(os.path.join(tmp_path, f"CR06-frozen/step{stop:05d}.pth"), weights_only=False)
    for k in ("mem", "mem_valid", "mem_writes"):
        assert torch.equal(end["head"][k], src["head"][k]), k
    rows = [json.loads(x) for x in open(os.path.join(tmp_path, "CR06-frozen_journal.jsonl"))]
    assert [r["step"] for r in rows] == list(range(at + 1, stop + 1))
    labeled = [r for r in rows if r["type"] == "labeled"]
    assert labeled and all(r["crr_write"] == "denied_memory_frozen" for r in labeled)
    online = torch.load(os.path.join(tmp_path, f"C01/step{stop:05d}.pth"), weights_only=False)
    assert int(online["head"]["mem_writes"].sum()) > int(src["head"]["mem_writes"].sum())
