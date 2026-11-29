"""PCM: preserve a support-query affinity through refinement (spec §3).

Pipeline for one episode (all on the *unrefined* encoder outputs, i.e. before any CRR head):

1. Selector. X_s = support feature rows (N_s x D) chosen by the PCM selector (default: positive 8x8
   occupancy of the support mask; PM01 alternatives `bilinear_half`, `nearest_center`, `occupancy_half`).
   Selected rows are *not* multiplied by occupancy. N_s = 0 is an error. X_q = all 1024 query rows.
2. Paired SVD. A = X_q X_s^T = U S V^T (reduced exact FP32 SVD of the detached A by default; PM04
   `lowrank` = seeded Halko svd_lowrank with q = k and 4 power iterations). k = min(K, N_s, 1024).
   Each paired mode is oriented so that the largest-|entry| of the U column is positive (first index
   breaks ties), flipping U and V together. P_s = V_k^T X_s, P_q = U_k^T X_q: bases detached, the
   multiplication by live features differentiable. PM03 `map` / `qr` replace the bases (see `_init`).
3. Refinement (Eqs 3-5). Stage `support`: tokens P_s attend to X_s; stage `query`: P_q attend to X_q;
   stage `joint`: self-attention over concat(S, Q) then split (`self_only`: the same joint weights on
   each set separately; `off`: identity). One head, width D, bias-free W_Q, W_K, W_V per stage,
   B = Q K^T / sqrt(D). Normalizations (`attn`):
     sigmoid_sum            s(B) V
     sigmoid_norm_residual  [s(B) / (rowsum s(B) + 1e-6)] V + H
     sigmoid_norm           [s(B) / (rowsum s(B) + 1e-6)] V           (PM06)
     sigmoid_residual       s(B) V + H                                (PM06)
     softmax_residual       softmax_keys(B) V + H
     context_mean           [s(B) / n_keys] V
   The residual adds the stage's query input H, not the values.
4. Similarity M_ij = sim(S_i, Q_j) (rows support, columns query), sim = dot | cos (eps 1e-4).
5. Plan (detached by default). Marginals from s_i = mean cosine of initial prototype i to the eligible
   pixels of its own side: s_plus_1 (default), uniform, softmax, l1, energy, log_energy; positive,
   finite and unit-sum or an error. transport = sinkhorn (log domain, entropic eps 0.1, potentials start
   at 0, fixed row/column sweeps, residual gate 1e-4; failure raises SinkhornError) | product (u v^T) |
   uniform_plan (1/k^2) | off (ones) | assignment (min-cost permutation, mass 1/k, uniform u = v only).
   scale = unit (W = T) | k (W = k T); `off` always uses ones.
6. Target. Spectral R = sim(P_s, P_q) (live unless ref = detached); FG loading g_j = sum_p U_pj^2 m_q[p]
   (stop-gradient; m_q soft bilinear projection or hard bilinear > .5) and R_ij = W_ij g_j. Shams roll
   the spectral reference columns by +1, or roll g by +1 before weighting.
7. Loss on W_hat = M * W against R: sum ||.||_F^2 | mean (sum / k^2) | l1norm (each operand divided by
   its own L1 norm; denominators live unless the reference is detached; zero denominator raises).

Also here: PM13 FG energy, PM14 affinity CE and its frozen scorer, PM12 flat-reference probe and the
PM02/PM03 affinity-scoring diagnostic.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .alp import project

D = 256
GRID = 32
NORM_EPS = 1e-4          # cos similarity operand floor
ATTN_EPS = 1e-6          # row-normalized sigmoid denominator
SINKHORN_TOL = 1e-4
TIE_RTOL = 1e-6          # relative singular-value gap logged as a tie
PM14_SCALE = 20.0

PCM_DEFAULTS = {          # = P02 (teammate-style cosine spectral parent)
    "K": 16,
    "selector": "occupancy_pos",      # occupancy_pos | bilinear_half | nearest_center | occupancy_half
    "svd": "exact",                   # exact | lowrank
    "bases": "detached",              # detached | live (PM04-live, deferred)
    "init": "svd",                    # svd | map | qr  (PM03)
    "head_init": "fanin_uniform",     # fanin_uniform | identity | wv_identity_over_k | metric (PM07)
    "attn": "sigmoid_norm_residual",
    "within": "both",                 # both | support | query | neither
    "joint": "full",                  # full | self_only | off
    "sim": "cos",                     # cos | dot
    "marginal": "s_plus_1",           # s_plus_1 | uniform | softmax | l1 | energy | log_energy
    "transport": "sinkhorn",          # sinkhorn | product | uniform_plan | off | assignment
    "eps": 0.1,
    "sweeps": 50,
    "homotopy": None,                 # None | list of eps values (PM10), `sweeps` each
    "solver": "native",               # native (model device, FP32) | cpu64 (labeled CPU64 numerics)
    "unrolled": False,                # PM10: differentiate through the fixed sweeps (live cost)
    "scale": "k",                     # unit | k
    "target": "spectral",             # spectral | fg
    "sham": False,
    "ref": "live",                    # live | detached
    "m_q": "soft",                    # soft | hard (bilinear > .5)
    "reduction": "sum",               # sum | mean | l1norm
    "path_norms": True,               # log reference vs prediction path gradient norms (telemetry only)
}

ATTN = ("sigmoid_sum", "sigmoid_norm_residual", "sigmoid_norm", "sigmoid_residual", "softmax_residual",
        "context_mean")
_CHOICES = {
    "selector": ("occupancy_pos", "bilinear_half", "nearest_center", "occupancy_half"),
    "svd": ("exact", "lowrank"), "bases": ("detached", "live"), "init": ("svd", "map", "qr"),
    "head_init": ("fanin_uniform", "identity", "wv_identity_over_k", "metric"), "attn": ATTN,
    "within": ("both", "support", "query", "neither"), "joint": ("full", "self_only", "off"),
    "sim": ("cos", "dot"), "marginal": ("s_plus_1", "uniform", "softmax", "l1", "energy", "log_energy"),
    "transport": ("sinkhorn", "product", "uniform_plan", "off", "assignment"), "solver": ("native", "cpu64"),
    "scale": ("unit", "k"), "target": ("spectral", "fg"), "ref": ("live", "detached"),
    "m_q": ("soft", "hard"), "reduction": ("sum", "mean", "l1norm"),
}


class PCMError(RuntimeError):
    pass


class SinkhornError(PCMError):
    pass


def full_params(over=None):
    """PCM_DEFAULTS + overrides, validated (unknown keys or values are errors)."""
    p = dict(PCM_DEFAULTS)
    for k, v in (over or {}).items():
        if k not in p:
            raise KeyError(f"unknown PCM parameter {k}")
        p[k] = v
    for k, ch in _CHOICES.items():
        if p[k] not in ch:
            raise ValueError(f"PCM {k}={p[k]!r} not in {ch}")
    if p["transport"] == "assignment" and p["marginal"] != "uniform":
        raise ValueError("assignment control requires uniform marginals (spec PM09)")
    if p["init"] != "svd" and p["target"] == "fg":
        raise ValueError("no fg target without U (spec PM03)")
    if int(p["K"]) < 1 or int(p["sweeps"]) < 1:
        raise ValueError("K and sweeps must be positive")
    if p["homotopy"] is not None:
        p["homotopy"] = [float(e) for e in p["homotopy"]]
    return p


# ---------------------------------------------------------------------------------------------- selector
def select_support(s_mask, selector="occupancy_pos", grid=GRID):
    """s_mask: H x W {0,1} -> (bool index over grid*grid rows, occupancy values grid*grid)."""
    occ = project(s_mask, "occupancy", grid).reshape(-1)
    if selector == "occupancy_pos":
        sel = occ > 0
    elif selector == "occupancy_half":
        sel = occ >= 0.5
    elif selector == "bilinear_half":
        sel = project(s_mask, "bilinear", grid).reshape(-1) > 0.5
    elif selector == "nearest_center":
        # nearest sample at each 8x8 block centre (3.5, 3.5): ties go to the higher source index (spec §1
        # resampling rule), i.e. pixel 8i + 4.
        b = s_mask.shape[-1] // grid
        sel = s_mask[b // 2::b, b // 2::b].reshape(-1) > 0
    else:
        raise ValueError(selector)
    if not bool(sel.any()):
        raise PCMError(f"empty PCM support selector ({selector})")
    return sel, occ


def query_loading_mask(q_mask, kind="soft", grid=GRID):
    m = project(q_mask, "bilinear", grid).reshape(-1)
    return m if kind == "soft" else (m > 0.5).float()


# ---------------------------------------------------------------------------------------------- SVD
def orient(U, V):
    """Make the largest-|entry| of each U column positive (first index on ties); flip U and V together."""
    idx = U.abs().argmax(0)                       # argmax returns the first maximal index
    sgn = torch.sign(U.gather(0, idx[None])[0])
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    return U * sgn, V * sgn, sgn


def paired_svd(A, k, method="exact", seed=0):
    """A: n_q x n_s -> oriented (U_k, S_k, V_k, info). Exact reduced FP32 SVD or seeded Halko lowrank."""
    if method == "exact":
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)
        V = Vh.transpose(0, 1)
        U, S, V = U[:, :k], S, V[:, :k]
        S_all = S
        S = S[:k]
        native_flip = None
    else:
        with torch.random.fork_rng(devices=[A.device] if A.device.type == "cuda" else []):
            torch.manual_seed(int(seed))
            U, S, V = torch.svd_lowrank(A, q=k, niter=4)
        U, S, V = U[:, :k], S[:k], V[:, :k]
        S_all = None
        native_flip = True
    U, V, sgn = orient(U, V)
    info = {"flipped": int((sgn < 0).sum())}
    if S_all is None:
        S_all = S
    tot = float((S_all.double() ** 2).sum()) if method == "exact" else float(A.double().pow(2).sum())
    info["energy_k"] = float((S.double() ** 2).sum()) / tot if tot > 0 else float("nan")
    smax = float(S_all[0]) if S_all.numel() else 0.0
    tol = smax * max(A.shape) * torch.finfo(torch.float32).eps
    info["rank"] = int((S_all > tol).sum())
    p = S_all.double() / S_all.double().sum() if float(S_all.sum()) > 0 else None
    info["eff_rank"] = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())) if p is not None else 0.0
    top = S_all[: min(k + 1, S_all.numel())].double()
    gaps = (top[:-1] - top[1:]).abs() <= TIE_RTOL * max(smax, 1e-30)
    info["ties"] = int(gaps.sum())
    info["native_flip"] = native_flip
    return U, S, V, info


# ---------------------------------------------------------------------------------------------- attention
def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(NORM_EPS)


def sim(a, b, kind):
    """a: n x D, b: m x D -> n x m."""
    return a @ b.t() if kind == "dot" else _unit(a) @ _unit(b).t()


def attend(H, KV, wq, wk, wv, norm):
    """One refinement stage: query tokens H (n x D), keys/values KV (m x D)."""
    B = (H @ wq) @ (KV @ wk).t() / math.sqrt(H.shape[1])
    V = KV @ wv
    if norm == "softmax_residual":
        return F.softmax(B, dim=1) @ V + H
    s = torch.sigmoid(B)
    if norm == "sigmoid_sum":
        return s @ V
    if norm == "sigmoid_residual":
        return s @ V + H
    if norm in ("sigmoid_norm", "sigmoid_norm_residual"):
        out = (s / (s.sum(1, keepdim=True) + ATTN_EPS)) @ V
        return out + H if norm == "sigmoid_norm_residual" else out
    if norm == "context_mean":
        return (s / KV.shape[0]) @ V
    raise ValueError(norm)


class Stage(nn.Module):
    """Bias-free W_Q, W_K, W_V (D x D, applied as x @ W). `metric` ties W_K to W_Q."""

    def __init__(self, init, K, gen, dim=D):
        super().__init__()
        b = 1.0 / math.sqrt(dim)

        def uni():
            return (torch.rand(dim, dim, generator=gen) * 2 - 1) * b

        eye = torch.eye(dim)
        wq, wk, wv = uni(), uni(), uni()          # always draw three so RNG use is init-independent
        self.tied = init == "metric"
        if init == "identity":
            wq, wk, wv = eye * b, eye * b, eye * b
        elif init == "wv_identity_over_k":
            wv = eye / K
        elif init == "metric":
            wq = eye * b
        self.wq = nn.Parameter(wq)
        self.wk = None if self.tied else nn.Parameter(wk)
        self.wv = nn.Parameter(wv)

    def forward(self, H, KV, norm):
        return attend(H, KV, self.wq, self.wq if self.tied else self.wk, self.wv, norm)


# ---------------------------------------------------------------------------------------------- plan
def marginal(s, rule, energy=None):
    """s: k mean cosines (detached) -> positive unit-sum marginal; errors instead of fallbacks."""
    if rule == "uniform":
        m = torch.ones_like(s)
    elif rule == "s_plus_1":
        m = s + 1
    elif rule == "softmax":
        return _check_marginal(F.softmax(s, 0), rule)
    elif rule == "l1":
        m = s.abs()
    elif rule == "energy":
        m = energy
    elif rule == "log_energy":
        m = torch.log1p(energy)
    else:
        raise ValueError(rule)
    tot = m.sum()
    if not torch.isfinite(tot) or float(tot) == 0:
        raise PCMError(f"marginal {rule}: zero or non-finite denominator")
    return _check_marginal(m / tot, rule)


def _check_marginal(m, rule):
    if not bool(torch.isfinite(m).all()) or not bool((m > 0).all()):
        raise PCMError(f"marginal {rule}: non-positive or non-finite entry")
    if abs(float(m.sum()) - 1) > 1e-5:
        raise PCMError(f"marginal {rule}: sum {float(m.sum())} != 1")
    return m


def sinkhorn(C, u, v, eps=0.1, sweeps=50, homotopy=None, tol=SINKHORN_TOL):
    """Log-domain Sinkhorn for min <C,T> + eps sum T log T, T1 = u, T^T 1 = v.

    Potentials f, g are in cost units and start at zero; one sweep = exact row then exact column
    log-normalization. `homotopy`: list of eps values, `sweeps` sweeps each, potentials carried over.
    After the fixed sweeps the plan must be finite with max |marginal residual| <= tol, else SinkhornError.
    Differentiable in C when C requires grad (unrolled), otherwise a constant.
    """
    logu, logv = u.log(), v.log()
    f = torch.zeros_like(u)
    g = torch.zeros_like(v)
    schedule = [(float(e), int(sweeps)) for e in homotopy] if homotopy else [(float(eps), int(sweeps))]
    for e, n in schedule:
        for _ in range(n):
            f = e * (logu - torch.logsumexp((g[None, :] - C) / e, dim=1))
            g = e * (logv - torch.logsumexp((f[:, None] - C) / e, dim=0))
    e = schedule[-1][0]
    T = torch.exp((f[:, None] + g[None, :] - C) / e)
    Td = T.detach()
    res = max(float((Td.sum(1) - u).abs().max()), float((Td.sum(0) - v).abs().max()))
    info = {"residual": res, "sweeps": sum(n for _, n in schedule), "eps": e}
    if not bool(torch.isfinite(T).all()) or not math.isfinite(res) or res > tol:
        raise SinkhornError(f"Sinkhorn failed: residual {res:.3g} after {info['sweeps']} sweeps (tol {tol})")
    info["objective"] = float((C.detach() * Td).sum() + e * (Td * Td.clamp_min(1e-38).log()).sum())
    return T, info


def assignment_plan(C):
    """Min-cost permutation with mass 1/k (literal uniform-marginal plus-entropy control, PM09)."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(C.detach().double().cpu().numpy())
    k = C.shape[0]
    T = torch.zeros_like(C)
    T[torch.as_tensor(r), torch.as_tensor(c)] = 1.0 / k
    return T


def plan(M, u, v, p):
    """-> (W multiplicative weights k x k, telemetry). Detached unless p['unrolled']."""
    k = M.shape[0]
    tel = {}
    kind = p["transport"]
    if kind == "off":
        return torch.ones_like(M), {"plan": "off"}
    if kind == "product":
        T = u[:, None] * v[None, :]
    elif kind == "uniform_plan":
        T = torch.full_like(M, 1.0 / k ** 2)
    elif kind == "assignment":
        T = assignment_plan(1 - M)
    else:
        C = 1 - (M if p["unrolled"] else M.detach())
        uu, vv = u.detach(), v.detach()
        if p["solver"] == "cpu64":
            T, info = sinkhorn(C.double().cpu(), uu.double().cpu(), vv.double().cpu(), p["eps"], p["sweeps"],
                               p["homotopy"])
            T = T.to(device=M.device, dtype=M.dtype)
        else:
            T, info = sinkhorn(C, uu, vv, p["eps"], p["sweeps"], p["homotopy"])
        tel.update({f"plan_{a}": b for a, b in info.items()})
    if not p["unrolled"]:
        T = T.detach()
    Td = T.detach()
    tel["plan_mass"] = float(Td.sum())
    tel["plan_entropy"] = float(-(Td * Td.clamp_min(1e-38).log()).sum())
    tel["plan_diag_mass"] = float(Td.diagonal().sum())
    return (k * T if p["scale"] == "k" else T), tel


# ---------------------------------------------------------------------------------------------- loss
def reduce_loss(W_hat, R, reduction, ref_detached=False):
    if reduction == "sum":
        return ((W_hat - R) ** 2).sum()
    if reduction == "mean":
        return ((W_hat - R) ** 2).sum() / W_hat.numel()
    if reduction == "l1norm":
        a, b = W_hat.abs().sum(), R.abs().sum()
        if float(a.detach()) == 0 or float(b.detach()) == 0:
            raise PCMError("l1norm reduction: zero L1 denominator")
        if ref_detached:
            b = b.detach()
        return ((W_hat / a - R / b) ** 2).sum()
    raise ValueError(reduction)


def _qr_basis(n, k, gen, like):
    q, r = torch.linalg.qr(torch.randn(n, k, generator=gen, dtype=torch.float32))
    q = q * torch.sign(torch.diagonal(r)).where(torch.diagonal(r) != 0, torch.ones(k))
    return q.to(like.device, like.dtype)


class PCMModule(nn.Module):
    """Trainable PCM refinement heads (three stages) plus the loss. Lives in ArmModel.aux_modules['pcm']."""

    def __init__(self, params, seed=None):
        super().__init__()
        self.p = full_params(params)
        self.seed = 0 if seed is None else int(seed)
        gen = torch.Generator().manual_seed(self.seed)
        self.stages = nn.ModuleDict({n: Stage(self.p["head_init"], int(self.p["K"]), gen)
                                     for n in ("support", "query", "joint")})

    def episode_seed(self, step):
        return (self.seed * 1_000_003 + (0 if step is None else int(step))) % (2 ** 31)

    # -------------------------------------------------------------------------------- pieces
    def prototypes(self, X_s, X_q, step=None):
        """-> P_s, P_q (k x D), U (n_q x k, or None), svd info. P_s/P_q live in the features."""
        p = self.p
        k = min(int(p["K"]), X_s.shape[0], X_q.shape[0])
        A = X_q @ X_s.t()
        Ad = A if p["bases"] == "live" else A.detach()
        U, S, V, info = paired_svd(Ad, k, p["svd"], self.episode_seed(step))
        info["k"] = k
        if p["init"] == "svd":
            return V.t() @ X_s, U.t() @ X_q, (U, V), info
        if p["init"] == "map":
            return X_s.mean(0, keepdim=True).expand(k, -1), X_q.mean(0, keepdim=True).expand(k, -1), (U, V), info
        gen = torch.Generator().manual_seed(self.episode_seed(step) ^ 0x5A5A)
        Uq, Vs = _qr_basis(X_q.shape[0], k, gen, X_q), _qr_basis(X_s.shape[0], k, gen, X_s)
        return Vs.t() @ X_s, Uq.t() @ X_q, (U, V), info

    def _refine(self, P_s, P_q, X_s, X_q, norm, st, p):
        S, Q = P_s, P_q
        if p["within"] in ("both", "support"):
            S = st["support"](P_s, X_s, norm)
        if p["within"] in ("both", "query"):
            Q = st["query"](P_q, X_q, norm)
        S1, Q1 = S, Q
        if p["joint"] == "full":
            Z = st["joint"](torch.cat([S, Q]), torch.cat([S, Q]), norm)
            S, Q = Z[: S.shape[0]], Z[S.shape[0]:]
        elif p["joint"] == "self_only":
            S, Q = st["joint"](S, S, norm), st["joint"](Q, Q, norm)
        return S1, Q1, S, Q

    # -------------------------------------------------------------------------------- forward
    def forward(self, fs, fq, s_mask, q_mask, step=None, return_parts=False):
        """fs, fq: D x 32 x 32 (unrefined, live); masks 256 x 256 -> (loss, telemetry[, parts])."""
        p = self.p
        Dd = fs.shape[0]
        sel, occ = select_support(s_mask, p["selector"], fs.shape[-1])
        X_s = fs.reshape(Dd, -1).t()[sel]
        X_q = fq.reshape(Dd, -1).t()
        P_s, P_q, (U, V), info = self.prototypes(X_s, X_q, step)
        k = info["k"]
        S1, Q1, S, Q = self._refine(P_s, P_q, X_s, X_q, p["attn"], self.stages, p)
        M = sim(S, Q, p["sim"])

        with torch.no_grad():                       # marginals from the initial prototypes, detached
            s_s = (_unit(P_s) @ _unit(X_s).t()).mean(1)
            s_q = (_unit(P_q) @ _unit(X_q).t()).mean(1)
            e_s = ((P_s @ X_s.t()) ** 2).mean(1)
            e_q = ((P_q @ X_q.t()) ** 2).mean(1)
            u = marginal(s_s, p["marginal"], e_s)
            v = marginal(s_q, p["marginal"], e_q)
        W, ptel = plan(M, u, v, p)

        ref_detached = p["ref"] == "detached"
        if p["init"] != "svd":                      # PM03: detached paired-SVD cosine reference
            R_true = sim(V.t() @ X_s, U.t() @ X_q, "cos").detach()
            ref_detached = True
        elif p["target"] == "spectral":
            R_true = sim(P_s, P_q, p["sim"])
            if ref_detached:
                R_true = R_true.detach()
        if p["target"] == "spectral":
            R = torch.roll(R_true, 1, dims=1) if p["sham"] else R_true
        else:
            with torch.no_grad():
                g_true = ((U ** 2) * query_loading_mask(q_mask, p["m_q"], fq.shape[-1])[:, None]).sum(0)
            g = torch.roll(g_true, 1) if p["sham"] else g_true
            Wd = W.detach()
            R_true, R = Wd * g_true[None, :], Wd * g[None, :]
        W_hat = M * W
        loss = reduce_loss(W_hat, R, p["reduction"], ref_detached)

        tel = {"pcm_loss": float(loss.detach()), "pcm_Ns": int(sel.sum()), "pcm_k": k,
               "pcm_rank": info["rank"], "pcm_eff_rank": info["eff_rank"], "pcm_energy_k": info["energy_k"],
               "pcm_ties": info["ties"], "pcm_flipped": info["flipped"],
               "pcm_purity": float(occ[sel].mean()), "pcm_occ_pos": int((occ > 0).sum()),
               "pcm_ref_diff": float((R.detach() - R_true.detach()).norm()),
               "pcm_W_hat_norm": float(W_hat.detach().norm()), "pcm_R_norm": float(R.detach().norm()),
               "pcm_M0": float(sim(P_s, P_q, p["sim"]).detach().diagonal().mean()),
               "pcm_M1": float(sim(S1, Q1, p["sim"]).detach().diagonal().mean()),
               "pcm_M2": float(M.detach().diagonal().mean()),
               "pcm_u_min": float(u.min()), "pcm_v_min": float(v.min())}
        if p["sham"]:
            tel["pcm_informative"] = int(tel["pcm_ref_diff"] > 0)
        if p["target"] == "fg":
            tel["pcm_g_sum"] = float(g_true.sum())
        tel.update({f"pcm_{a}": b for a, b in ptel.items() if not isinstance(b, str)})
        if p["path_norms"] and loss.requires_grad and torch.is_grad_enabled():
            tel.update(self._path_norms(W_hat, R, p["reduction"], ref_detached, fs, fq))
        if return_parts:
            return loss, tel, {"W_hat": W_hat, "R": R, "R_true": R_true, "M": M, "W": W, "U": U, "V": V,
                               "P_s": P_s, "P_q": P_q, "S": S, "Q": Q, "u": u, "v": v, "X_s": X_s, "X_q": X_q}
        return loss, tel

    def _path_norms(self, W_hat, R, reduction, ref_detached, fs, fq):
        """Gradient norms (to the unrefined features) of the prediction path (R held fixed) and of the
        reference path (W_hat held fixed); and of the loss to the PCM heads. Telemetry only."""
        out = {}
        params = [q for q in self.parameters() if q.requires_grad]
        for name, loss in (("pred", reduce_loss(W_hat, R.detach(), reduction, True)),
                           ("ref", reduce_loss(W_hat.detach(), R, reduction, ref_detached))):
            if not loss.requires_grad:
                out[f"pcm_gn_{name}"] = 0.0
                continue
            feats = [x for x in (fs, fq) if x.requires_grad]
            gs = torch.autograd.grad(loss, feats, retain_graph=True, allow_unused=True) if feats else []
            out[f"pcm_gn_{name}"] = float(sum(float((g.double() ** 2).sum()) for g in gs if g is not None) ** 0.5)
            if name == "pred" and params:
                gh = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                out["pcm_gn_heads"] = float(sum(float((g.double() ** 2).sum()) for g in gh if g is not None) ** 0.5)
        return out


# ---------------------------------------------------------------------------------------------- PM12 probe
@torch.no_grad()
def flat_reference_probe(W_hat, R, reduction="sum"):
    """PM12 scores (diagnostic): true reference, one-step shift, mean over all non-identity cyclic column
    shifts, and a constant matrix with the same Frobenius norm as R. No learning claim."""
    k = R.shape[1]
    flat = torch.full_like(R, float(R.norm()) / math.sqrt(R.numel()))
    shifts = [reduce_loss(W_hat, torch.roll(R, s, dims=1), reduction) for s in range(1, k)]
    return {"true": float(reduce_loss(W_hat, R, reduction)),
            "shift1": float(shifts[0]) if shifts else None,
            "shift_mean": float(torch.stack(shifts).mean()) if shifts else None,
            "flat": float(reduce_loss(W_hat, flat, reduction))}


# ---------------------------------------------------------------------------------------------- PM02/PM03 scoring
@torch.no_grad()
def affinity_scoring(X_s, X_q, k):
    """Relative Frobenius error of rank-k reconstructions of A = X_q X_s^T: paired truncated SVD and the
    support-only projection X_q V_s V_s^T X_s^T (V_s: top-k right singular vectors of uncentered X_s)."""
    A = X_q @ X_s.t()
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    Ak = (U[:, :k] * S[:k]) @ Vh[:k]
    Vs = torch.linalg.svd(X_s, full_matrices=False)[2][:k].t()
    Aso = X_q @ Vs @ Vs.t() @ X_s.t()
    n = A.norm().clamp_min(1e-30)
    return {"k": k, "err_truncated": float((A - Ak).norm() / n), "err_support_only": float((A - Aso).norm() / n),
            "energy_k": float((S[:k] ** 2).sum() / (S ** 2).sum())}


# ---------------------------------------------------------------------------------------------- PM13
def fg_energy_loss(fs, fq, s_mask, q_mask, K=16, full=False, selector="occupancy_pos"):
    """L = sum_{j<=k} s_j^2 (1 - g_j), s_j = U_j^T A V_j live with detached bases, g from the hard query
    mask (bilinear > .5), detached. full=True: sum over BG query pixels p and support rows i of A_pi^2."""
    Dd = fs.shape[0]
    sel, _ = select_support(s_mask, selector, fs.shape[-1])
    X_s = fs.reshape(Dd, -1).t()[sel]
    X_q = fq.reshape(Dd, -1).t()
    A = X_q @ X_s.t()
    m = query_loading_mask(q_mask, "hard", fq.shape[-1])
    if full:
        return (A ** 2 * (1 - m)[:, None]).sum(), {"pm13_Ns": int(sel.sum())}
    k = min(int(K), X_s.shape[0], X_q.shape[0])
    U, _, V, info = paired_svd(A.detach(), k)
    sig = (U * (A @ V)).sum(0)                      # u_j^T A v_j, live in A
    g = ((U ** 2) * m[:, None]).sum(0).detach()
    return (sig ** 2 * (1 - g)).sum(), {"pm13_Ns": int(sel.sum()), "pm13_k": k, "pm13_ties": info["ties"]}


# ---------------------------------------------------------------------------------------------- PM14
def affinity_logits(qfeat, sfeat, smask, rank=None, out_size=256):
    """PM14 logits [BG, FG]: FG = 20 max_i A_pi, A cosine query-to-support-FG (positive occupancy rows),
    optionally the rank-r reconstruction U_k U_k^T A V_k V_k^T with detached bases and live A;
    BG = 20 max_i cos(z_p, b_i) over raw support BG rows (occupancy = 0). Bilinear upsampling."""
    Dd, h, w = qfeat.shape
    occ = project(smask, "occupancy", h).reshape(-1)
    Xs = sfeat.reshape(Dd, -1).t()
    Z = _unit(qfeat.reshape(Dd, -1).t())
    fg, bg = Xs[occ > 0], Xs[occ == 0]
    if fg.shape[0] == 0 or bg.shape[0] == 0:
        raise PCMError(f"PM14 needs support FG and BG rows (FG {fg.shape[0]}, BG {bg.shape[0]})")
    A = Z @ _unit(fg).t()
    if rank is not None:
        k = min(int(rank), A.shape[0], A.shape[1])
        U, _, V, _ = paired_svd(A.detach(), k)
        A = U @ (U.t() @ A @ V) @ V.t()
    lg = torch.stack([PM14_SCALE * (Z @ _unit(bg).t()).max(1).values, PM14_SCALE * A.max(1).values])
    return F.interpolate(lg.reshape(1, 2, h, w), size=(out_size, out_size), mode="bilinear",
                         align_corners=False)[0]


def affinity_ce_loss(fs, fq, s_mask, q_mask, rank=None):
    lg = affinity_logits(fq, fs, s_mask, rank)
    return F.cross_entropy(lg[None], q_mask[None].long())
