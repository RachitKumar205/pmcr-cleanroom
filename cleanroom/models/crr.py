"""Class-relational refinement (CRR) head, spec §4 "Defined CRR module and policies".

Registered as head "crr" (cleanroom.arms.hooks.HEADS). forward(fs, fq, ctx) -> (fs', fq') on D x 32 x 32
encoder features; after_update(ctx) performs the class-memory write (training only, under no_grad).

Pipeline for one episode (all live, nothing detached in the support path):
  1. Support centroids from the occupied support sites (m > 0 of the ALP occupancy projection of the
     post-augmentation 256 x 256 support mask). Count n = min(10, N, max(1, floor(A_256 / 80))) with A_256
     the FG pixel area and N the number of selected cells; empty FG or N = 0 is an error. Seeds: the
     selected cell nearest the mean cell coordinate, then greedy farthest-point (squared grid distance to
     the closest chosen seed); every tie in native row-major order. Then 5 soft updates
     r_ij = softmax_j(-||x_i - c_j||^2), c_j = sum_i r_ij x_i / (sum_i r_ij + 1e-6).
  2. Bag B (nodes x D, nodes = 10 support slots + nq query descriptors + 16 class rows x 5 memory slots):
     support slots padded to 10; query descriptors from a learned bias-free spatial map 1024 -> nq applied
     to every feature channel (one shared matrix); memory rows read from buffers with explicit valid masks.
     The active episode class is excluded from the read; never-written rows (absent/unseen classes) stay
     masked. Invalid rows are zero.
  3. Graph: E = (B W1)(B W2)^T / sqrt(D_s); G = softmax over valid nodes, per channel, of E (B Wg);
     B' = B + G * B, invalid rows zero.
  4. Kernel attention: X = W_c B'^T (channel x node); M1 = X T1, M2 = X T2 (two bias-free node -> tap
     maps); A[o,i,t] = taps * softmax_t(M1[o,t] + M2[i,t]); conv weight A * K, trainable bias, stride 1,
     padding k // 2.
  5. Feature path: query residual F'_q = F_q + gain * conv(F_q) (default), support+query residual with the
     same episode kernel, or query replacement F'_q = gain * conv(F_q) (no identity path).

Memory write policy (after_update, training only): only labeled episodes whose target is a supervised
seen class write, using the detached centroids of that episode (after the forward used the bank). First
write of a class row: n_mem draws with replacement from its centroids; later writes: min(n_mem, n)
distinct centroids into distinct sampled slots, other valid entries retained. SSL (target -1) reads but
never writes. Draws come from SeedSequence(head seed, spawn_key=(WRITE_TAG, step)); the head seed is a
buffer, so checkpoints restore bank, masks, counters and the draw derivation exactly. Evaluation
(ctx.training False or module in eval mode) never mutates state.

Parameter keys (params dict; {} is C01):
  path            query | support_query | replace
  kernel_mode     dynamic | static            (static: constant spatial attention, A = scale / taps)
  op              conv | transformer          (C07 bag-attention Transformer, query only)
  gain            float multiplier of the convolution output (constant, not trained)
  rescale         True: gate scale = taps (x9 for 3x3); False: plain softmax (CR02 rescaling off)
  norm            tap | out | in | joint      (CR03 normalization axis; scale = size of normalized axes)
  gate_terms      both | m1 | m2              (CR03 single-branch gates)
  graph           on | bypass | shuffle       (CR04)
  memory          online | off | frozen       (CR06; frozen requires a non-empty cloned bank)
  centroids       soft | pooled               (CR07 pooled: one unweighted mean in one slot)
  centroid_updates  int (5; CR07 seeds-only: 0)
  count           area | feature | fixed1     (CR07: floor(N/80) numerator, or n = 1)
  selector        occupancy | bilinear_hard   (CR07 crr.mask=bilinear_hard: bilinear > .5)
  init            kaiming | dirac             (CR08)
  nq, d_s, ksize  16, 256, 3                  (CR08 geometry sweeps)
  n_support, n_classes, n_mem   10, 16, 5
  seen_classes    classes allowed to write (Stage 1: liver 1, left kidney 3, spleen 4)
  readout         None | native | bypass | static | bypass_query | static_query | taps_center |
                  taps_neighbors | taps_none   (frozen readouts only; any value other than None/native refuses
                  training). taps_*: the gate A (static or dynamic, as trained) is multiplied by a fixed tap
                  mask: centre tap only, the eight off-centre taps only, or no taps (bias only)
                  (spec/crr-mechanism-readouts.md, CR11).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..arms import hooks
from .alp import project

WRITE_TAG, SHUFFLE_TAG, EVAL_TAG = 101, 102, 103
EPS_C = 1e-6
AREA_DIV = 80

DEFAULT_PARAMS = {
    "path": "query", "kernel_mode": "dynamic", "op": "conv", "gain": 1.0, "rescale": True,
    "norm": "tap", "gate_terms": "both", "graph": "on", "memory": "online",
    "centroids": "soft", "centroid_updates": 5, "count": "area", "selector": "occupancy",
    "init": "kaiming", "nq": 16, "d_s": 256, "ksize": 3, "n_support": 10, "n_classes": 16, "n_mem": 5,
    "dim": 256, "grid": 32, "seen_classes": (1, 3, 4), "readout": None,
}
CHOICES = {
    "path": ("query", "support_query", "replace"), "kernel_mode": ("dynamic", "static"),
    "op": ("conv", "transformer"), "norm": ("tap", "out", "in", "joint"), "gate_terms": ("both", "m1", "m2"),
    "graph": ("on", "bypass", "shuffle"), "memory": ("online", "off", "frozen"),
    "centroids": ("soft", "pooled"), "count": ("area", "feature", "fixed1"),
    "selector": ("occupancy", "bilinear_hard"), "init": ("kaiming", "dirac"),
    "readout": (None, "native", "bypass", "static", "bypass_query", "static_query",
                "taps_center", "taps_neighbors", "taps_none"),
}


TAP_READOUTS = ("taps_center", "taps_neighbors", "taps_none")


class CRRError(RuntimeError):
    pass


def _fan_in_uniform(lin):
    """U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for a bias-free linear map."""
    b = 1.0 / math.sqrt(lin.weight.shape[1])
    nn.init.uniform_(lin.weight, -b, b)
    return lin


def _linear(i, o):
    return _fan_in_uniform(nn.Linear(i, o, bias=False))


# ---------------------------------------------------------------------- support centroids
def centroid_count(area, n_cells, rule="area", cap=10):
    """n = min(cap, N, max(1, floor(numerator / 80))); numerator A_256 (area) or N (feature)."""
    if area <= 0 or n_cells <= 0:
        raise CRRError(f"CRR support selector empty (A_256={area}, N={n_cells})")
    if rule == "fixed1":
        return 1
    num = area if rule == "area" else n_cells
    return int(min(cap, n_cells, max(1, num // AREA_DIV)))


def seed_order(coords, n):
    """coords: N x 2 integer grid coordinates in row-major order. First seed nearest the mean coordinate,
    then greedy farthest-point by squared distance to the closest chosen seed; ties -> lowest index."""
    c = np.asarray(coords, dtype=np.float64)
    mean = c.mean(0)
    d0 = ((c - mean) ** 2).sum(1)
    seeds = [int(np.argmin(d0))]                       # argmin returns the first (row-major) minimum
    closest = ((c - c[seeds[0]]) ** 2).sum(1)
    while len(seeds) < n:
        cand = closest.copy()
        cand[seeds] = -1.0
        j = int(np.argmax(cand))                       # first maximum = row-major tie order
        seeds.append(j)
        closest = np.minimum(closest, ((c - c[j]) ** 2).sum(1))
    return seeds


def support_centroids(fs, s_mask, p):
    """fs: D x g x g (live), s_mask: 256 x 256 post-augmentation. Returns (n x D centroids, info)."""
    D, g = fs.shape[0], fs.shape[-1]
    area = int((s_mask > 0).sum())
    if p["selector"] == "occupancy":
        sel = project(s_mask, "occupancy", g) > 0
    else:
        sel = project(s_mask, "bilinear", g) > 0.5
    flat = sel.reshape(-1)
    n_cells = int(flat.sum())
    idx = torch.nonzero(flat, as_tuple=False)[:, 0]    # row-major
    X = fs.reshape(D, -1)[:, idx].t()                  # N x D
    if p["centroids"] == "pooled":
        if area <= 0 or n_cells <= 0:
            raise CRRError(f"CRR support selector empty (A_256={area}, N={n_cells})")
        return X.mean(0, keepdim=True), {"A": area, "N": n_cells, "n": 1}
    n = centroid_count(area, n_cells, p["count"], p["n_support"])
    ic = idx.cpu().numpy()
    coords = np.stack([ic // g, ic % g], 1)
    seeds = seed_order(coords, n)
    C = X[torch.as_tensor(seeds, device=X.device)]
    for _ in range(int(p["centroid_updates"])):
        d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)          # N x n
        r = F.softmax(-d2, dim=1)
        C = (r.t() @ X) / (r.sum(0)[:, None] + EPS_C)
    return C, {"A": area, "N": n_cells, "n": n, "seeds": seeds}


# ---------------------------------------------------------------------- module
class CRR(nn.Module):
    def __init__(self, params, seed=None):
        super().__init__()
        unknown = set(params) - set(DEFAULT_PARAMS)
        if unknown:
            raise KeyError(f"crr: unknown params {sorted(unknown)}")
        p = {**DEFAULT_PARAMS, **params}
        for k, opts in CHOICES.items():
            if p[k] not in opts:
                raise ValueError(f"crr: {k}={p[k]!r} not in {opts}")
        if p["op"] == "transformer" and p["path"] != "query":
            raise ValueError("crr: the C07 transformer is query-only here (support+query needs C03 as parent)")
        p["seen_classes"] = tuple(int(c) for c in p["seen_classes"])
        self.p = p
        D, k = p["dim"], int(p["ksize"])
        self.taps = k * k
        self.n_nodes = p["n_support"] + p["nq"] + p["n_classes"] * p["n_mem"]
        self.register_buffer("seed", torch.tensor(int(seed or 0), dtype=torch.long))
        self.register_buffer("mem", torch.zeros(p["n_classes"], p["n_mem"], D))
        self.register_buffer("mem_valid", torch.zeros(p["n_classes"], p["n_mem"], dtype=torch.bool))
        self.register_buffer("mem_writes", torch.zeros(p["n_classes"], dtype=torch.long))
        self.register_buffer("mem_denied", torch.zeros((), dtype=torch.long))
        # bag + graph
        self.qmap = _linear(p["grid"] ** 2, p["nq"])
        self.W1, self.W2 = _linear(D, p["d_s"]), _linear(D, p["d_s"])
        self.Wg = _linear(D, D)
        if p["op"] == "conv":
            self.Wc = _linear(D, D)
            self.T1, self.T2 = _linear(self.n_nodes, self.taps), _linear(self.n_nodes, self.taps)
            K = torch.empty(D, D, self.taps)
            if p["init"] == "dirac":
                K.zero_()
                K[torch.arange(D), torch.arange(D), self.taps // 2] = 1.0
            else:   # Kaiming normal, fan-in, linear activation (gain 1), times 0.1
                K.normal_(0.0, 1.0 / math.sqrt(D * self.taps)).mul_(0.1)
            self.K = nn.Parameter(K)
            self.bias = nn.Parameter(torch.zeros(D))
        else:
            self.attn = nn.MultiheadAttention(D, 8, dropout=0.0, batch_first=True)
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.ffn = nn.Sequential(nn.Linear(D, 2 * D), nn.ReLU(), nn.Linear(2 * D, D))
            b = 1.0 / math.sqrt(D)
            nn.init.uniform_(self.attn.in_proj_weight, -b, b)
            nn.init.zeros_(self.attn.in_proj_bias)
            for lin in (self.attn.out_proj, self.ffn[0], self.ffn[2]):
                bb = 1.0 / math.sqrt(lin.weight.shape[1])
                nn.init.uniform_(lin.weight, -bb, bb)
                nn.init.zeros_(lin.bias)

    def param_groups(self):
        return {"crr_graph": [self.W1.weight, self.W2.weight, self.Wg.weight]}

    # ------------------------------------------------------------------ bag
    def read_mask(self, target):
        """Valid memory slots for reading: written slots, minus the active class row; none if memory off."""
        m = self.mem_valid.clone()
        if self.p["memory"] == "off":
            m.zero_()
        elif 0 <= target < m.shape[0]:
            m[target] = False
        return m

    def bag(self, cents, fq, target):
        p, D = self.p, fq.shape[0]
        n = cents.shape[0]
        S = cents.new_zeros(p["n_support"], D)
        S = torch.cat([cents, S[n:]], 0)
        s_valid = torch.arange(p["n_support"], device=fq.device) < n
        Q = self.qmap(fq.reshape(D, -1)).t()                           # nq x D
        rmask = self.read_mask(target)
        M = self.mem.reshape(-1, D)
        valid = torch.cat([s_valid, torch.ones(p["nq"], dtype=torch.bool, device=fq.device), rmask.reshape(-1)])
        B = torch.cat([S, Q, M], 0) * valid[:, None]
        return B, valid, rmask

    # ------------------------------------------------------------------ graph
    def shuffle_perm(self, n_valid, ctx):
        if ctx.training and ctx.step is not None:
            key = (SHUFFLE_TAG, int(ctx.step))
        else:
            key = (SHUFFLE_TAG, EVAL_TAG, max(int(ctx.target_class), 0))
        rng = np.random.default_rng(np.random.SeedSequence(int(self.seed), spawn_key=key))
        return rng.permutation(n_valid)

    def graph(self, B, valid, ctx):
        if self.p["graph"] == "bypass":
            return B, {}
        E = self.W1(B) @ self.W2(B).t() / math.sqrt(self.p["d_s"])     # nodes x nodes
        info = {}
        if self.p["graph"] == "shuffle":
            cols = torch.nonzero(valid, as_tuple=False)[:, 0]
            perm = torch.as_tensor(self.shuffle_perm(len(cols), ctx), device=cols.device)
            E = E.clone()
            E[:, cols] = E[:, cols[perm]]
            info["shuffle_moved"] = float((perm != torch.arange(len(cols), device=cols.device)).float().mean())
        L = (E @ self.Wg(B)).masked_fill(~valid[:, None], float("-inf"))
        G = F.softmax(L, dim=0)                                          # over valid nodes, per channel
        return (B + G * B) * valid[:, None], info

    # ------------------------------------------------------------------ kernel
    def gate(self, Bp):
        p, taps = self.p, self.taps
        D = Bp.shape[1]
        X = self.Wc(Bp).t()                                              # D x nodes
        M1, M2 = self.T1(X), self.T2(X)                                  # D x taps each: [o,t], [i,t]
        if p["gate_terms"] == "both":
            L = M1[:, None, :] + M2[None, :, :]
        elif p["gate_terms"] == "m1":
            L = M1[:, None, :].expand(D, D, taps)
        else:
            L = M2[None, :, :].expand(D, D, taps)
        norm = p["norm"]
        if norm == "tap":
            A, size = F.softmax(L, -1), taps
        elif norm == "out":
            A, size = F.softmax(L, 0), D
        elif norm == "in":
            A, size = F.softmax(L, 1), D
        else:
            A, size = F.softmax(L.reshape(D * D, taps), 0).reshape(D, D, taps), D * D
        return A * size if p["rescale"] else A

    def conv(self, x, A):
        k = int(self.p["ksize"])
        W = (A * self.K).reshape(self.K.shape[0], self.K.shape[1], k, k)
        return F.conv2d(x[None], W, self.bias, stride=1, padding=k // 2)[0]

    def transformer(self, fq, Bp, valid):
        D = fq.shape[0]
        x = fq.reshape(D, -1).t()[None]                                  # 1 x HW x D
        a, _ = self.attn(x, Bp[None], Bp[None], key_padding_mask=~valid[None], need_weights=False)
        y = self.ln1(x + a)
        z = self.ln2(y + self.ffn(y))
        return z[0].t().reshape(fq.shape)

    # ------------------------------------------------------------------ forward
    def forward(self, fs, fq, ctx):
        p = self.p
        training = bool(ctx.training) and self.training
        ro = p["readout"]
        if training and ro not in (None, "native"):
            raise CRRError(f"crr readout={ro} is a frozen diagnostic, not a training path")
        if training and p["memory"] == "frozen" and not bool(self.mem_valid.any()):
            raise CRRError("crr memory=frozen needs the cloned bank of a trained prefix, not a pristine bank")
        target = int(ctx.target_class)
        cents, cinfo = support_centroids(fs, ctx.s_mask, p)
        if training:
            ctx.extra["crr_centroids"] = cents.detach()
        if ro == "bypass":
            return fs, fq
        dynamic = p["kernel_mode"] == "dynamic" and ro != "static"
        need_bag = p["op"] == "transformer" or dynamic
        gstats, A = {}, None
        if need_bag:
            B, valid, rmask = self.bag(cents, fq, target)
            Bp, gstats = self.graph(B, valid, ctx)
        if p["op"] == "transformer":
            out = (fs, fq if ro == "bypass_query" else self.transformer(fq, Bp, valid))
        else:
            A = self.gate(Bp) if dynamic else self.static_gate(fs)
            if ro in TAP_READOUTS:
                A = A * self.tap_mask(ro, A)
            A_q = self.static_gate(fs) if ro == "static_query" else A
            g = float(p["gain"])
            fs2 = fs + g * self.conv(fs, A) if p["path"] == "support_query" else fs
            if ro == "bypass_query":
                fq2 = fq
            else:
                y = g * self.conv(fq, A_q)
                fq2 = y if p["path"] == "replace" else fq + y
            out = (fs2, fq2)
        if training:
            t = ctx.telemetry
            t.update(crr_A=cinfo["A"], crr_N=cinfo["N"], crr_n=cinfo["n"])
            if need_bag:
                t.update(crr_valid_nodes=int(valid.sum()), crr_mem_rows=int(self.mem_valid.any(1).sum()),
                         crr_mem_read_rows=int(rmask.any(1).sum()))
                t.update({f"crr_{k}": v for k, v in gstats.items()})
            if A is not None:
                t["crr_gate_max"] = float(A.detach().amax(-1).mean())
            t["crr_dq_rel"] = float((out[1] - fq).detach().norm() / fq.detach().norm().clamp_min(1e-12))
        return out

    def tap_mask(self, ro, ref):
        """CR11 tap mask over the row-major k x k taps: centre only, off-centre only, or none."""
        m = ref.new_zeros(self.taps)
        centre = self.taps // 2
        if ro == "taps_center":
            m[centre] = 1.0
        elif ro == "taps_neighbors":
            m[:] = 1.0
            m[centre] = 0.0
        elif ro != "taps_none":
            raise CRRError(ro)
        return m

    def static_gate(self, ref):
        """Constant spatial attention with the dynamic gate's scale convention: scale / taps per tap
        (with rescaling, every entry is 1, i.e. the ungated base kernel K)."""
        D = self.K.shape[0]
        scale = self.taps if self.p["rescale"] else 1.0
        return ref.new_full((D, D, self.taps), scale / self.taps)

    # ------------------------------------------------------------------ memory write
    @torch.no_grad()
    def after_update(self, ctx):
        if not (ctx.training and self.training):
            return
        tel = ctx.telemetry
        ep = ctx.ep or {}
        target = int(ctx.target_class)
        if ep.get("type") != "labeled" or target < 0:
            tel["crr_write"] = "ssl_no_write"
            return
        if self.p["memory"] != "online":
            tel["crr_write"] = f"denied_memory_{self.p['memory']}"
            self.mem_denied += 1
            return
        if target not in self.p["seen_classes"] or target >= self.mem.shape[0]:
            tel["crr_write"] = f"denied_unseen_{target}"
            self.mem_denied += 1
            return
        cents = ctx.extra.get("crr_centroids")
        if cents is None or cents.shape[0] == 0:
            raise CRRError("crr after_update: no centroids from this episode's forward")
        if ctx.step is None:
            raise CRRError("crr memory write needs the episode step for its seeded draw")
        rng = np.random.default_rng(np.random.SeedSequence(int(self.seed), spawn_key=(WRITE_TAG, int(ctx.step))))
        n, S = cents.shape[0], self.mem.shape[1]
        if not bool(self.mem_valid[target].any()):
            ci = rng.integers(0, n, size=S)
            si = np.arange(S)
            kind = "first"
        else:
            k = min(S, n)
            ci = rng.choice(n, size=k, replace=False)
            si = rng.choice(S, size=k, replace=False)
            kind = "update"
        ci_t = torch.as_tensor(ci, device=cents.device)
        si_t = torch.as_tensor(si, device=self.mem.device)
        self.mem[target, si_t] = cents[ci_t].to(self.mem.dtype)
        self.mem_valid[target, si_t] = True
        self.mem_writes[target] += 1
        tel.update(crr_write=kind, crr_write_class=target, crr_write_slots=",".join(map(str, si.tolist())),
                   crr_write_src=",".join(map(str, ci.tolist())))


@hooks.head("crr")
def build_crr(params, seed):
    return CRR(dict(params or {}), seed)
