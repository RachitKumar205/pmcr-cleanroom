"""PCM machinery (cleanroom.models.pcm) and PCM arms (cleanroom.arms.pcm) on small synthetic tensors."""
import copy
import io
import math

import pytest
import torch
import torch.nn.functional as F

from cleanroom import arms
from cleanroom.arms import hooks
from cleanroom.arms import pcm as pcm_arms
from cleanroom.data import manifest as mf
from cleanroom.models import pcm as M
from cleanroom.models.arm_model import ArmModel, EpisodeContext
from cleanroom.models.encoder import Encoder
from cleanroom.train import loop
from test_pipeline import _fold_inputs, raw  # noqa: F401  (module fixture)


def _feats(seed, rank=6, noise=0.1, D=256):
    """Low-rank-plus-noise D x 32 x 32 features (Sinkhorn converges on these at eps .1 in 50 sweeps)."""
    g = torch.Generator().manual_seed(seed)
    B = torch.randn(D, rank, generator=g)
    C = torch.randn(rank, 1024, generator=g)
    return (B @ C + noise * torch.randn(D, 1024, generator=g)).reshape(D, 32, 32)


def _masks():
    sm = torch.zeros(256, 256)
    sm[64:160, 80:200] = 1
    qm = torch.zeros(256, 256)
    qm[70:150, 60:180] = 1
    return sm, qm


def _run(over, fs=None, fq=None, seed=3, grad=True, sm=None, qm=None):
    fs = _feats(0) if fs is None else fs
    fq = _feats(1) if fq is None else fq
    fs, fq = fs.clone().requires_grad_(grad), fq.clone().requires_grad_(grad)
    m0, m1 = _masks()
    mod = M.PCMModule(over, seed)
    loss, tel, parts = mod(fs, fq, m0 if sm is None else sm, m1 if qm is None else qm, step=7, return_parts=True)
    return mod, fs, fq, loss, tel, parts


# ---------------------------------------------------------------------------------------------- SVD
def test_svd_orientation_and_prototypes():
    torch.manual_seed(0)
    A = torch.randn(40, 12)
    U, S, V, info = M.paired_svd(A, 5)
    idx = U.abs().argmax(0)
    assert (U.gather(0, idx[None])[0] > 0).all()
    U2, S2, V2, _ = M.paired_svd(-A, 5)          # sign of A flips one side only; orientation fixes U
    assert torch.allclose(U2, U, atol=1e-5) and torch.allclose(V2, -V, atol=1e-5)
    Ufull, Sfull, Vfull, _ = M.paired_svd(A, 12)
    assert torch.allclose((Ufull * Sfull) @ Vfull.t(), A, atol=1e-4)
    # paired prototypes: raw reference P_s P_q^T = Sigma_k
    Xs, Xq = torch.randn(12, 8), torch.randn(40, 8)
    A = Xq @ Xs.t()
    U, S, V, _ = M.paired_svd(A, 4)
    Ps, Pq = V.t() @ Xs, U.t() @ Xq
    assert torch.allclose(Ps @ Pq.t(), torch.diag(S), atol=1e-3)
    assert info["rank"] == 12 and 0 < info["energy_k"] <= 1


def test_orient_first_index_breaks_ties():
    U = torch.tensor([[-1.0, 0.5], [1.0, -0.5]])
    V = torch.ones(3, 2)
    Uo, Vo, sgn = M.orient(U, V)
    assert sgn.tolist() == [-1.0, 1.0] and Uo[0, 0] == 1 and (Vo[:, 0] == -1).all()


def test_ties_logged_for_repeated_spectrum():
    A = torch.zeros(10, 6)
    A[:6, :6] = torch.eye(6)
    _, _, _, info = M.paired_svd(A, 3)
    assert info["ties"] >= 3


def test_lowrank_matches_exact_subspace():
    g = torch.Generator().manual_seed(2)
    A = torch.randn(200, 5, generator=g) @ torch.diag(torch.tensor([50.0, 20, 10, 5, 2])) @ torch.randn(5, 60, generator=g)
    U1, S1, V1, _ = M.paired_svd(A, 4, "exact")
    U2, S2, V2, i2 = M.paired_svd(A, 4, "lowrank", seed=11)
    assert torch.allclose(S1, S2, rtol=1e-3)
    assert torch.allclose(U1, U2, atol=1e-3) and torch.allclose(V1, V2, atol=1e-3)   # same canonical sign
    U3, *_ = M.paired_svd(A, 4, "lowrank", seed=11)
    assert torch.equal(U2, U3) and "flipped" in i2


# ---------------------------------------------------------------------------------------------- Sinkhorn
def test_sinkhorn_marginals_and_residual():
    g = torch.Generator().manual_seed(0)
    k = 6
    C = torch.rand(k, k, generator=g) * 2
    u = torch.rand(k, generator=g) + 0.5
    v = torch.rand(k, generator=g) + 0.5
    u, v = u / u.sum(), v / v.sum()
    T, info = M.sinkhorn(C, u, v, 0.1, 50)
    assert info["residual"] <= 1e-4 and info["sweeps"] == 50
    assert torch.allclose(T.sum(1), u, atol=1e-4) and torch.allclose(T.sum(0), v, atol=1e-6)
    T64, _ = M.sinkhorn(C.double(), u.double(), v.double(), 0.1, 50)
    assert torch.allclose(T64.float(), T, atol=1e-5)
    Th, ih = M.sinkhorn(C, u, v, 0.1, 125, homotopy=[1, 0.5, 0.25, 0.1])
    assert ih["sweeps"] == 500 and ih["eps"] == 0.1 and torch.allclose(Th, T64.float(), atol=1e-4)


def test_sinkhorn_failure_is_an_error():
    C = torch.tensor([[0.0, 50.0], [50.0, 0.0]])
    u = torch.tensor([0.9, 0.1])
    v = torch.tensor([0.1, 0.9])       # transport against a huge cost: one sweep cannot balance rows
    with pytest.raises(M.SinkhornError):
        M.sinkhorn(C, u, v, 0.1, 1)
    with pytest.raises(M.SinkhornError):
        M.sinkhorn(torch.full((2, 2), float("nan")), torch.tensor([.5, .5]), torch.tensor([.5, .5]), 0.1, 50)


def test_unrolled_sinkhorn_gradcheck():
    g = torch.Generator().manual_seed(4)
    C = (torch.rand(3, 3, generator=g, dtype=torch.float64)).requires_grad_()
    u = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    v = torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda c: M.sinkhorn(c, u, v, 0.5, 50, tol=1e-6)[0], (C,))


def test_marginal_rules():
    s = torch.tensor([0.2, -0.3, 0.5, 0.1])
    e = torch.tensor([1.0, 2.0, 3.0, 4.0])
    for rule in ("uniform", "s_plus_1", "softmax", "l1", "energy", "log_energy"):
        m = M.marginal(s, rule, e)
        assert abs(float(m.sum()) - 1) < 1e-6 and (m > 0).all()
    assert torch.allclose(M.marginal(s, "s_plus_1"), (s + 1) / (s + 1).sum())
    assert torch.allclose(M.marginal(s, "log_energy", e), torch.log1p(e) / torch.log1p(e).sum())
    with pytest.raises(M.PCMError):
        M.marginal(torch.zeros(3), "l1")                 # zero denominator: error, not uniform fallback
    with pytest.raises(M.PCMError):
        M.marginal(torch.tensor([0.0, 0.5]), "l1")       # a zero entry is not a positive marginal


def test_plan_kinds_and_scale():
    k = 4
    Mm = torch.eye(k) * 0.9
    u = v = torch.full((k,), 1 / k)
    base = M.full_params({})
    W, _ = M.plan(Mm, u, v, {**base, "transport": "product"})
    assert torch.allclose(W, k * u[:, None] * v[None])
    W, _ = M.plan(Mm, u, v, {**base, "transport": "uniform_plan", "scale": "unit"})
    assert torch.allclose(W, torch.full((k, k), 1 / k ** 2))
    W, _ = M.plan(Mm, u, v, {**base, "transport": "off"})
    assert torch.equal(W, torch.ones(k, k))
    W, tel = M.plan(Mm, u, v, base)
    assert tel["plan_residual"] <= 1e-4 and abs(float(W.sum()) - k) < 1e-3
    W64, _ = M.plan(Mm, u, v, {**base, "solver": "cpu64"})
    assert W64.dtype == torch.float32 and torch.allclose(W64, W, atol=1e-5)


def test_assignment_control():
    pytest.importorskip("scipy.optimize")
    Mm = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.0, 0.1], [0.0, 0.2, 0.7]])
    u = v = torch.full((3,), 1 / 3)
    W, _ = M.plan(Mm, u, v, M.full_params({"transport": "assignment", "marginal": "uniform"}))
    assert torch.allclose(W, torch.tensor([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]]))
    with pytest.raises(ValueError):
        M.full_params({"transport": "assignment"})       # only with uniform u = v


# ---------------------------------------------------------------------------------------------- attention
def test_attention_normalizations():
    g = torch.Generator().manual_seed(1)
    H, KV = torch.randn(3, 8, generator=g), torch.randn(5, 8, generator=g)
    wq, wk, wv = (torch.randn(8, 8, generator=g) for _ in range(3))
    B = (H @ wq) @ (KV @ wk).t() / math.sqrt(8)
    V = KV @ wv
    s = torch.sigmoid(B)
    expect = {
        "sigmoid_sum": s @ V,
        "sigmoid_norm_residual": (s / (s.sum(1, keepdim=True) + 1e-6)) @ V + H,
        "sigmoid_norm": (s / (s.sum(1, keepdim=True) + 1e-6)) @ V,
        "sigmoid_residual": s @ V + H,
        "softmax_residual": F.softmax(B, 1) @ V + H,
        "context_mean": (s / 5) @ V,
    }
    assert set(expect) == set(M.ATTN)
    for norm, e in expect.items():
        assert torch.allclose(M.attend(H, KV, wq, wk, wv, norm), e, atol=1e-5), norm


def test_stage_inits():
    g = torch.Generator().manual_seed(0)
    st = M.Stage("fanin_uniform", 16, g)
    assert st.wq.abs().max() <= 1 / 16 and st.wk is not None and st.wq.shape == (256, 256)
    st = M.Stage("identity", 16, torch.Generator().manual_seed(0))
    assert torch.allclose(st.wv, torch.eye(256) / 16)
    st = M.Stage("wv_identity_over_k", 16, torch.Generator().manual_seed(0))
    assert torch.allclose(st.wv, torch.eye(256) / 16) and not torch.allclose(st.wq, torch.eye(256) / 16)
    st = M.Stage("metric", 16, torch.Generator().manual_seed(0))
    assert st.wk is None and len(list(st.parameters())) == 2
    a, b = M.PCMModule({}, 5), M.PCMModule({}, 5)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    assert not torch.equal(a.stages["support"].wq, a.stages["query"].wq)    # independent per stage


def test_joint_self_only_uses_joint_weights():
    mod, fs, fq, loss, tel, parts = _run({"joint": "self_only", "within": "neither", "transport": "off"}, grad=False)
    j = mod.stages["joint"]
    S = j(parts["P_s"], parts["P_s"], "sigmoid_norm_residual")
    Q = j(parts["P_q"], parts["P_q"], "sigmoid_norm_residual")
    assert torch.allclose(parts["S"], S, atol=1e-5) and torch.allclose(parts["Q"], Q, atol=1e-5)
    _, _, _, l0, _, p0 = _run({"joint": "off", "within": "neither", "transport": "off"}, grad=False)
    assert float(l0) < 1e-8 and torch.equal(p0["S"], p0["P_s"])           # PM05 W0: identically zero


# ---------------------------------------------------------------------------------------------- forward
@pytest.mark.parametrize("over", [{}, {"target": "fg"}, {"reduction": "mean"}, {"reduction": "l1norm"},
                                  {"marginal": "energy"}, {"init": "map", "ref": "detached"},
                                  {"init": "qr", "ref": "detached"}, {"svd": "lowrank"}, {"head_init": "metric"},
                                  {"selector": "nearest_center"}, {"m_q": "hard", "target": "fg"},
                                  {"transport": "product"}, {"solver": "cpu64"}])
def test_shapes_and_gradients(over):
    mod, fs, fq, loss, tel, parts = _run(over)
    k = tel["pcm_k"]
    assert k == 16 and parts["M"].shape == (k, k) and parts["P_s"].shape == (k, 256)
    assert parts["X_q"].shape == (1024, 256) and parts["X_s"].shape[0] == tel["pcm_Ns"]
    assert not parts["U"].requires_grad and not parts["V"].requires_grad       # detached bases
    assert not parts["W"].requires_grad and not parts["u"].requires_grad       # detached plan / marginals
    loss.backward()
    assert fs.grad is not None and float(fs.grad.norm()) > 0 and float(fq.grad.norm()) > 0
    used = [mod.stages["support"].wq, mod.stages["query"].wq, mod.stages["joint"].wv]
    assert all(p.grad is not None and float(p.grad.norm()) > 0 for p in used)
    assert math.isfinite(tel["pcm_loss"]) and tel["pcm_gn_pred"] > 0


def test_reductions_relation():
    _, _, _, ls, _, ps = _run({}, grad=False)
    _, _, _, lm, _, _ = _run({"reduction": "mean"}, grad=False)
    assert torch.allclose(lm, ls / 16 ** 2, rtol=1e-5)
    with pytest.raises(M.PCMError):
        M.reduce_loss(torch.zeros(2, 2), torch.ones(2, 2), "l1norm")


def test_reference_paths():
    _, _, _, _, tl, _ = _run({})
    _, _, _, _, td, _ = _run({"ref": "detached"})
    _, _, _, _, tf, _ = _run({"target": "fg"})
    assert tl["pcm_gn_ref"] > 0 and td["pcm_gn_ref"] == 0.0 and tf["pcm_gn_ref"] == 0.0
    assert abs(tl["pcm_loss"] - td["pcm_loss"]) < 1e-4 * max(1, tl["pcm_loss"])     # same value, other path


def test_fg_loading_definition():
    _, _, _, _, tel, parts = _run({"target": "fg"}, grad=False)
    m = M.query_loading_mask(_masks()[1], "soft")
    g = ((parts["U"] ** 2) * m[:, None]).sum(0)
    assert ((g >= 0) & (g <= 1 + 1e-6)).all()
    assert torch.allclose(parts["R"], parts["W"] * g[None], atol=1e-6)


def test_shams_change_target():
    for target in ("spectral", "fg"):
        _, _, _, lt, tt, pt = _run({"target": target}, grad=False)
        _, _, _, ls, ts, ps = _run({"target": target, "sham": True}, grad=False)
        assert torch.equal(pt["W"], ps["W"]) and torch.equal(pt["M"], ps["M"])   # plan unchanged by the shift
        assert torch.allclose(ps["R_true"], pt["R"])
        assert ts["pcm_ref_diff"] > 0 and ts["pcm_informative"] == 1 and "pcm_informative" not in tt
        if target == "spectral":
            assert torch.equal(ps["R"], torch.roll(pt["R"], 1, dims=1))
        assert float(lt) != float(ls)


def test_sham_inactive_when_k_is_one():
    sm = torch.zeros(256, 256)
    sm[0:8, 0:8] = 1                                       # one occupied cell -> N_s = 1 -> k = 1
    for target in ("spectral", "fg"):
        _, _, _, _, tel, parts = _run({"target": target, "sham": True}, sm=sm, grad=False)
        assert tel["pcm_k"] == 1 and tel["pcm_ref_diff"] == 0 and tel["pcm_informative"] == 0


def test_selectors_and_empty_error():
    sm = torch.zeros(256, 256)
    sm[0:2, 0:2] = 1                         # occupancy 4/64 in one cell
    assert int(M.select_support(sm, "occupancy_pos")[0].sum()) == 1
    for sel in ("occupancy_half", "bilinear_half", "nearest_center"):
        with pytest.raises(M.PCMError):
            M.select_support(sm, sel)
    sm[0:8, 0:8] = 1
    sm[4, 12] = 1                            # centre pixel (4, 12) of cell (0, 1)
    assert M.select_support(sm, "nearest_center")[0].nonzero().flatten().tolist() == [0, 1]
    with pytest.raises(M.PCMError):
        M.select_support(torch.zeros(256, 256))


# ---------------------------------------------------------------------------------------------- PM12-PM14
def test_flat_probe_and_scoring():
    _, _, _, _, _, parts = _run({}, grad=False)
    pr = M.flat_reference_probe(parts["W_hat"], parts["R"])
    assert set(pr) == {"true", "shift1", "shift_mean", "flat"} and pr["shift1"] is not None
    sc = M.affinity_scoring(parts["X_s"], parts["X_q"], 6)
    assert sc["err_truncated"] < 0.2 and sc["err_truncated"] <= sc["err_support_only"] + 1e-6


def test_pm13_full_rank_identity():
    fs, fq = _feats(0, noise=1.0), _feats(1, noise=1.0)
    sm = torch.zeros(256, 256)
    sm[64:96, 64:96] = 1                     # N_s = 16 (occupancy-aligned) -> K=16 is full rank
    _, qm = _masks()
    lk, tk = M.fg_energy_loss(fs, fq, sm, qm, K=16)
    lf, _ = M.fg_energy_loss(fs, fq, sm, qm, full=True)
    assert tk["pm13_k"] == 16 and torch.allclose(lk, lf, rtol=1e-3)
    fs.requires_grad_()
    l, _ = M.fg_energy_loss(fs, fq, sm, qm, K=4)
    l.backward()
    assert float(fs.grad.norm()) > 0


def test_pm14_logits_and_scorer():
    fs, fq = _feats(0), _feats(1)
    sm, qm = _masks()
    raw_l = M.affinity_logits(fq, fs, sm)
    assert raw_l.shape == (2, 256, 256)
    sm2 = torch.zeros(256, 256)
    sm2[64:96, 64:96] = 1                    # 16 FG rows: rank-16 reconstruction is exact
    assert torch.allclose(M.affinity_logits(fq, fs, sm2, 16), M.affinity_logits(fq, fs, sm2), atol=1e-3)
    out = hooks.SCORERS["pm14_rank16"](fq, fs, sm, 2, "occupancy", {})
    assert out.shape == (2, 256, 256)
    fs.requires_grad_()
    M.affinity_ce_loss(fs, fq, sm, qm, rank=16).backward()
    assert float(fs.grad.norm()) > 0


# ---------------------------------------------------------------------------------------------- arms
@pytest.fixture
def crr_stub():
    arms.all_arms()                          # import every family first (the CRR family registers "crr")
    added = "crr" not in hooks.HEADS
    if added:
        hooks.HEADS["crr"] = lambda params, seed: None
    yield
    if added:
        del hooks.HEADS["crr"]


def test_every_pcm_arm_resolves(crr_stub):
    table = {k: v for k, v in arms.all_arms().items() if v["family"] == "pcm"}
    assert set(table) == set(pcm_arms.ARMS)
    for prefix in [f"P{i:02d}" for i in range(1, 12)] + [f"PM{i:02d}" for i in range(1, 15)] + ["I01"]:
        assert any(a.startswith(prefix) for a in table), prefix
    for aid, a in table.items():
        rec = arms.resolve(aid)
        assert rec["kind"] in ("train", "frozen", "deferred")
        if rec["kind"] == "frozen":
            assert rec["parent"] in table
        if rec["kind"] == "deferred":
            assert rec["reason"]
        for t in rec["switches"]["aux"]:
            if t["name"] == "pcm":
                assert t["params"] == M.full_params(t["params"])
    kinds = {a: arms.resolve(a)["kind"] for a in table}
    assert kinds["P07"] == "deferred" and kinds["PM04-live"] == "deferred" and kinds["PM12"] == "frozen"
    assert kinds["PM03-support_only"] == "frozen" and kinds["P02"] == "train" and kinds["I01-B01"] == "train"


def test_sham_mates_differ_only_in_sham(crr_stub):
    for a in ("P01", "P02", "P03", "P04", "P06", "P09", "P10"):
        t, s = arms.resolve(a)["switches"], arms.resolve(a + "s")["switches"]
        pt, ps = dict(t["aux"][0]["params"]), dict(s["aux"][0]["params"])
        assert not pt["sham"] and ps["sham"]
        ps["sham"] = False
        assert pt == ps and t["aux"][0]["weight"] == s["aux"][0]["weight"]
        assert {k: v for k, v in t.items() if k != "aux"} == {k: v for k, v in s.items() if k != "aux"}
    p10, p11 = arms.resolve("P10")["switches"], arms.resolve("P11")["switches"]
    assert p10["head"] == {"name": "crr", "params": {"path": "support_query"}} and p10["loss.dice"]
    assert p11["head"]["params"] == {"path": "replace"} and p11["loss.ce"] == "divided_by_classes"
    assert arms.resolve("P03")["switches"]["aux"][0]["weight"] == {"policy": "fixed", "value": 0.05}


def test_arm_model_aux_module_groups():
    b00 = ArmModel(Encoder(coco=False), arms.resolve("B00")["switches"])
    assert len(b00.aux_modules) == 0 and b00.head_param_groups() == {}
    enc = Encoder(coco=False)
    n_enc = len(list(enc.parameters()))
    m = ArmModel(enc, arms.resolve("P02")["switches"], head_seed=9)
    groups = m.head_param_groups()
    assert list(groups) == ["pcm"] and len(groups["pcm"]) == 9
    assert len(list(m.parameters())) == n_enc + 9
    m2 = ArmModel(Encoder(coco=False), arms.resolve("P02")["switches"], head_seed=9)
    assert all(torch.equal(a, b) for a, b in zip(m.aux_modules.parameters(), m2.aux_modules.parameters()))


# ---------------------------------------------------------------------------------------------- end to end
def _e2e(raw, arm):  # noqa: F811
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 6)
    ep = next(e for e in eps if e["type"] == "labeled")
    torch.manual_seed(0)
    model = ArmModel(Encoder(coco=False), arm["switches"], head_seed=5).train()
    opt = loop.make_optimizer(model.encoder)
    loop.add_head_groups(opt, model, arm["switches"])
    assert [g.get("name") for g in opt.param_groups] == [None, "pcm"]
    heads0 = copy.deepcopy(model.aux_modules.state_dict())
    t = loop.Trainer(0, preps, regions, eps, "/tmp/unused", torch.device("cpu"), {"fold": 0})
    return model, heads0, lambda: t.update(model, opt, ep["id"], arm, {}, io.StringIO())


def _with_sweeps(arm, n):
    arm = copy.deepcopy(arm)
    arm["switches"]["aux"][0]["params"]["sweeps"] = n
    return arm


@pytest.mark.parametrize("arm_id", ["P02", "P03"])
def test_trainer_update_end_to_end(raw, arm_id):  # noqa: F811
    """One Trainer.update for P02/P03. The randomly initialized (non-COCO) fixture encoder gives a slowly
    converging plan, so the exact 50-sweep record may hit the declared terminal Sinkhorn failure; that
    must surface as SinkhornError (never a silent extension). The plumbing is then checked on the same
    record with 500 sweeps (the PM10-sweeps500 numerical variant)."""
    arm = arms.resolve(arm_id)
    _, _, step = _e2e(raw, arm)
    try:
        rec = step()
        assert rec["pcm_plan_residual"] <= 1e-4
    except M.SinkhornError as e:
        assert "after 50 sweeps" in str(e)
    arm = _with_sweeps(arm, 500)
    model, heads0, step = _e2e(raw, arm)
    rec = step()
    assert rec["aux"][0]["name"] == "pcm" and rec["lam"] == 0.05 and rec["ga"] > 0
    assert rec["pcm_k"] >= 1 and rec["pcm_plan_residual"] <= 1e-4 and math.isfinite(rec["loss_aux"])
    assert rec["pcm_plan_sweeps"] == 500
    moved = [not torch.equal(heads0[k], v) for k, v in model.aux_modules.state_dict().items()]
    assert any(moved)
