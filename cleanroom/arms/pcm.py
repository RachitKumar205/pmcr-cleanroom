"""PCM arms (spec §3), the PCM entries of the CRR/PCM package and interaction blocks (§4 P10/P11, I01),
and their hook registration. Machinery: cleanroom.models.pcm.

Every PCM term is the aux term `pcm` with a *fully resolved* parameter dict (PCM_DEFAULTS = P02 plus the
arm's explicit overrides), so the arm record carries every PCM knob. A sweep row names one arm per listed
value (no Cartesian product). A listed value that equals its parent gets an alias ID of kind "deferred"
whose reason names the parent cell to reuse (spec §2 and line 182: reuse a cell only if all switches
match); it is never trained twice.
"""
from ..models import pcm as M
from . import hooks

M25 = {"policy": "match25"}


def FIX(v):
    return {"policy": "fixed", "value": v}


def pcm_term(weight, clip=None, **over):
    return {"name": "pcm", "params": M.full_params(over), "weight": weight, "clip": clip}


# parent parameter sets ------------------------------------------------------------------------------
P01_P = {"sim": "dot", "attn": "sigmoid_sum", "scale": "unit"}          # raw paper-form
P02_P = {}                                                               # = PCM_DEFAULTS
P03_P = {"target": "fg"}
P04_P = {"ref": "detached"}

CRR_SQ = {"name": "crr", "params": {"path": "support_query"}}           # C03/C04 background
CRR_REPL = {"name": "crr", "params": {"path": "replace"}}               # C05/C06 background
CRR_C01 = {"name": "crr", "params": {}}


def _pcm(params, weight, comparators, note, clip=None, kind="train", **extra):
    a = {"switches": {"aux": (pcm_term(weight, clip, **params),)}, "comparators": comparators,
         "note": note, "kind": kind}
    a["switches"].update(extra.pop("switches", {}))
    a.update(extra)
    return a


def _alias(of, value_note):
    return {"switches": ARMS[of]["switches"], "comparators": [of], "kind": "deferred",
            "note": f"{value_note}: identical switches to {of}",
            "reason": f"alias of {of} (identical switches); reuse that trained cell, never train twice"}


ARMS = {}

# ---------------------------------------------------------------------------------------------- P01-P09
ARMS["P01"] = _pcm(P01_P, FIX(0.5), ["B00", "B01", "P01s"],
                   "paper-form raw-dot spectral target, sigmoid sums, scale unit, Sinkhorn (s+1), lambda .5; "
                   "declared interpretation, needs numerical preflight")
ARMS["P01s"] = _pcm({**P01_P, "sham": True}, FIX(0.5), ["P01", "B00", "B01"], "P01, raw reference columns rolled +1")
ARMS["P02"] = _pcm(P02_P, FIX(0.05), ["B00", "B01", "P02s"],
                   "cosine spectral target, normalized sigmoid + residual, scale k, live reference, lambda .05")
ARMS["P02s"] = _pcm({"sham": True}, FIX(0.05), ["P02", "B00", "B01"], "P02, reference columns rolled +1")
ARMS["P03"] = _pcm(P03_P, FIX(0.05), ["B00", "B01", "P03s"], "P02 with FG-loading target, lambda .05 (fix-fg-lam005)")
ARMS["P03s"] = _pcm({**P03_P, "sham": True}, FIX(0.05), ["P03", "B00", "B01"], "P03, g rolled +1 before weighting")
ARMS["P04"] = _pcm(P04_P, FIX(0.05), ["P04s", "P02", "P02s"], "P02 with detached reference")
ARMS["P04s"] = _pcm({**P04_P, "sham": True}, FIX(0.05), ["P04", "P02", "P02s"],
                    "P02s with detached reference (st5-detach-shift; not the FG sham)")
for _id, _p, _lam, _parent in (("P05a", P03_P, 0.005, "P03"), ("P05b", P03_P, 0.5, "P03"),
                               ("P05c", P02_P, 0.005, "P02"), ("P05d", P02_P, 0.5, "P02")):
    ARMS[_id] = _pcm(_p, FIX(_lam), [_parent], f"{_parent} at lambda {_lam}; target-specific claims need its "
                                                 "shifted mate at this weight")
ARMS["P06"] = _pcm(P03_P, M25, ["B01", "B00", "P06s"], "P03 with match25 instead of fixed .05")
ARMS["P06s"] = _pcm({**P03_P, "sham": True}, M25, ["P06", "B01", "B00"], "P03s with match25")
ARMS["P07"] = _pcm(P02_P, {"policy": "ramp", "value": 0.05}, ["P02", "B00"],
                   "P02 with lambda_t = .05 min(1, t/5000)", kind="deferred",
                   reason="conditional (spec P07): only if the immediate-on P02 shows an insertion / "
                          "large-gradient problem worth isolating")
ARMS["P08a"] = _pcm(P02_P, FIX(0.05), ["P02"], "P02, lambda*grad(L_PCM) clipped to norm 1 over all reached params",
                    clip=1.0)
ARMS["P08b"] = _pcm(P03_P, FIX(0.05), ["P03"], "P03, lambda*grad(L_PCM) clipped to norm 1 over all reached params",
                    clip=1.0)
ARMS["P09"] = _pcm({**P03_P, "m_q": "hard"}, FIX(0.05), ["P03", "P09s"], "P03 with m_q = 1[bilinear > .5]")
ARMS["P09s"] = _pcm({**P03_P, "m_q": "hard", "sham": True}, FIX(0.05), ["P03s", "P09"], "P09 FG sham")

# ---------------------------------------------------------------------------------------------- P10/P11
ARMS["P10"] = _pcm(P03_P, FIX(0.05), ["C04", "P10s", "P03", "B00"],
                   "P03 on C04's CRR (support+query) + Dice background; PCM reads pre-CRR features",
                   switches={"head": CRR_SQ, "loss.dice": True})
ARMS["P10s"] = _pcm({**P03_P, "sham": True}, FIX(0.05), ["P10", "C04"], "P10 with FG sham",
                    switches={"head": CRR_SQ, "loss.dice": True})
ARMS["P11"] = _pcm(P01_P, FIX(0.5), ["C06", "B00"],
                   "raw paper-form P01 on C05 query-replacement CRR + Dice + CE divided by classes (= C06 background)",
                   switches={"head": CRR_REPL, "loss.dice": True, "loss.ce": "divided_by_classes"})

# ---------------------------------------------------------------------------------------------- I01 cells
ARMS["I01-P03"] = _pcm(P03_P, FIX(0.05), ["C01", "P03", "B00"],
                       "I01 cell C01 + P03 (Dice off); interaction [C01+X - C01] - [X - B00]",
                       switches={"head": CRR_C01})
ARMS["I01-B01"] = {"switches": {"head": CRR_C01, "aux": ({"name": "fg_ce", "params": {}, "weight": M25,
                                                           "clip": None},)},
                   "comparators": ["C01", "B01", "B00"], "kind": "train",
                   "note": "I01 cell C01 + FG CE (match25, Dice off)"}

# ---------------------------------------------------------------------------------------------- PM01-PM14
P02C = ["P02"]
for v in ("bilinear_half", "nearest_center", "occupancy_half"):
    ARMS[f"PM01-{v}"] = _pcm({"selector": v}, FIX(0.05), P02C, f"PCM selector {v}; ALP mask unchanged")
ARMS["PM01-occupancy_pos"] = _alias("P02", "PM01 default positive-occupancy selector")

for K in (8, 16, 32):
    ARMS[f"PM02-K{K}"] = _pcm({"K": K, "reduction": "mean"}, FIX(0.05), [f"PM02-K{x}" for x in (8, 16, 32) if x != K],
                              f"exact SVD K={K}, squared mean reduction (rank cell)")
ARMS["PM02-scoring"] = {"switches": ARMS["PM02-K16"]["switches"], "comparators": ["PM02-K16"], "kind": "frozen",
                        "parent": "PM02-K16",
                        "note": "frozen raw vs full vs truncated affinity scoring (models.pcm.affinity_scoring); "
                                "diagnostic strata, not a training gain"}

ARMS["PM03-map"] = _pcm({"init": "map", "ref": "detached"}, FIX(0.05), ["P04"],
                        "MAP init (mean support FG / mean all-query repeated to k); detached paired-SVD cosine ref")
ARMS["PM03-qr"] = _pcm({"init": "qr", "ref": "detached"}, FIX(0.05), ["P04"],
                       "seeded orthonormal pixel bases; detached paired-SVD cosine ref")
ARMS["PM03-support_only"] = {"switches": ARMS["P02"]["switches"], "comparators": ["P02"], "kind": "frozen",
                             "parent": "P02",
                             "note": "X_q V_s V_s^T X_s^T vs raw and paired-truncated affinity at matched rank "
                                     "(models.pcm.affinity_scoring); diagnostic scores only"}

ARMS["PM04-lowrank"] = _pcm({"svd": "lowrank"}, FIX(0.05), P02C, "seeded Halko svd_lowrank q=k, 4 power its")
ARMS["PM04-exact"] = _alias("P02", "PM04 exact SVD")
ARMS["PM04-live"] = _pcm({"bases": "live"}, FIX(0.05), P02C, "exact SVD bases not detached", kind="deferred",
                         reason="deferred until finite-derivative tests incl. repeated / near-repeated modes pass; "
                                "a failed derivative is an error, not an autograd fallback")

for v in ("neither", "support", "query"):
    ARMS[f"PM05-within_{v}"] = _pcm({"within": v}, FIX(0.05), P02C, f"within stages: {v}; joint full")
ARMS["PM05-within_both"] = _alias("P02", "PM05 within both")
for v in ("off", "self_only"):
    ARMS[f"PM05-joint_{v}"] = _pcm({"joint": v}, FIX(0.05), P02C, f"joint {v}; within both")
ARMS["PM05-joint_full"] = _alias("P02", "PM05 joint full")
ARMS["PM05-W0"] = _pcm({"within": "neither", "joint": "off", "transport": "off"}, FIX(0.05), P02C,
                       "prefix W0 = initial sim against its own true reference", kind="deferred",
                       reason="identically zero loss (spec PM05): diagnostic / no-op, not a learning arm")
ARMS["PM05-W1"] = _pcm({"joint": "off", "transport": "off"}, FIX(0.05), P02C, "prefix W1 = within sim, no weighting")
ARMS["PM09-off"] = _pcm({"transport": "off"}, FIX(0.05), P02C, "transport off (ones), no plan-mass comparison")
ARMS["PM05-W2"] = _alias("PM09-off", "PM05 prefix W2 = joint sim, no weighting")
ARMS["PM05-W3"] = _alias("P02", "PM05 prefix W3 = W2 * kT")

for v in ("sigmoid_sum", "sigmoid_norm", "sigmoid_residual", "softmax_residual", "context_mean"):
    ARMS[f"PM06-{v}"] = _pcm({"attn": v}, FIX(0.05), P02C, f"all stages {v}")

ARMS["PM07-identity"] = _pcm({"head_init": "identity"}, FIX(0.05), P02C, "W_Q = W_K = W_V = I/sqrt(256), all heads")
ARMS["PM07-wv_identity_over_k"] = _pcm({"head_init": "wv_identity_over_k"}, FIX(0.05), P02C,
                                       "W_V = I/K (K=16), default Q/K")
ARMS["PM07-metric"] = _pcm({"head_init": "metric"}, FIX(0.05), P02C, "W_Q = W_K tied per head, trained from I/sqrt(256)")
ARMS["PM07-fanin_uniform"] = _alias("P02", "PM07 default fan-in uniform init")

for v in ("uniform", "softmax", "l1", "energy", "log_energy"):
    ARMS[f"PM08-{v}"] = _pcm({"marginal": v}, FIX(0.05), P02C, f"marginal rule {v}")
ARMS["PM08-s_plus_1"] = _alias("P02", "PM08 (s+1) marginals")

ARMS["PM09-product"] = _pcm({"transport": "product"}, FIX(0.05), P02C, "plan u v^T on the same similarities")
ARMS["PM09-uniform_plan"] = _pcm({"transport": "uniform_plan"}, FIX(0.05), P02C, "plan 1/k^2")
ARMS["PM09-assignment"] = _pcm({"transport": "assignment", "marginal": "uniform"}, FIX(0.05), ["PM08-uniform"],
                               "uniform-marginal plus-positive-entropy control: min-cost permutation, mass 1/k")
ARMS["PM09-scale_unit"] = _pcm({"scale": "unit"}, FIX(0.05), P02C, "W = T")
ARMS["PM09-sinkhorn"] = _alias("P02", "PM09 Sinkhorn")
ARMS["PM09-scale_k"] = _alias("P02", "PM09 scale k")

ARMS["PM10-sweeps500"] = _pcm({"sweeps": 500}, FIX(0.05), P02C, "500 fixed log sweeps")
ARMS["PM10-sweeps50"] = _alias("P02", "PM10 50 sweeps")
ARMS["PM10-cpu64"] = _pcm({"solver": "cpu64"}, FIX(0.05), P02C, "explicit CPU64 solve of identical cost / marginals")
ARMS["PM10-homotopy"] = _pcm({"homotopy": [1.0, 0.5, 0.25, 0.1], "sweeps": 125}, FIX(0.05), P02C,
                             "eps 1, .5, .25, .1 with 125 sweeps each, potentials in cost units")
ARMS["PM10-unrolled"] = _pcm({"unrolled": True}, FIX(0.05), P02C,
                             "differentiate through the fixed 50 sweeps (live cost, detached marginals)",
                             kind="deferred", reason="optional (spec PM10 'if selected'); select explicitly after "
                                                     "the gradient check in tests/test_pcm.py passes on the server")

ARMS["PM11-mean"] = _pcm({"reduction": "mean"}, FIX(0.05), P02C, "squared mean (sum/k^2)")
ARMS["PM11-l1norm"] = _pcm({"reduction": "l1norm"}, FIX(0.05), P02C, "L1-normalized operands, live denominators")
ARMS["PM11-sum"] = _alias("P02", "PM11 squared sum")

ARMS["PM12"] = {"switches": ARMS["P02"]["switches"], "comparators": ["P02"], "kind": "frozen", "parent": "P02",
                "note": "flat reference probe (models.pcm.flat_reference_probe): true, shift1, mean nonidentity "
                        "shifts and equal-Frobenius constant, as scores; no learning claim"}


def _aux(name, params, weight=M25):
    return {"switches": {"aux": ({"name": name, "params": params, "weight": weight, "clip": None},)}}


ARMS["PM13"] = {**_aux("pcm_fg_energy", {"K": 16, "full": False}), "comparators": ["B00", "B01"], "kind": "train",
                "note": "sum_j s_j^2 (1 - g_j), hard query mask, K=16, match25"}
ARMS["PM13-full"] = {**_aux("pcm_fg_energy", {"K": 16, "full": True}), "comparators": ["PM13", "B00", "B01"],
                     "kind": "train", "note": "full-rank sibling sum_{p in BG, i} A_pi^2, match25"}
for v, r in (("raw", None), ("rank16", 16)):
    ARMS[f"PM14-{v}"] = {**_aux("pcm_affinity_ce", {"rank": r}), "comparators": ["B00", "B01"], "kind": "train",
                         "note": f"direct affinity CE ({v}), match25; ALP inference kept"}
    sw = {**_aux("pcm_affinity_ce", {"rank": r})["switches"], "eval.scorer": f"pm14_{v}"}
    ARMS[f"PM14-{v}-infer"] = {"switches": sw, "comparators": [f"PM14-{v}"], "kind": "frozen", "parent": f"PM14-{v}",
                               "note": "frozen PM14 logits used instead of ALP; does not establish learning"}


# ---------------------------------------------------------------------------------------------- hooks
@hooks.aux_module("pcm")
def _pcm_module(params, seed):
    return M.PCMModule(params, seed)


@hooks.aux("pcm")
def pcm_aux(ctx, params):
    mods = getattr(ctx.model, "aux_modules", None)
    if mods is None or "pcm" not in mods:
        raise RuntimeError("PCM aux needs ArmModel.aux_modules['pcm'] (hooks.AUX_MODULES framework support)")
    mod = mods["pcm"]
    if M.full_params(params) != mod.p:
        raise RuntimeError("PCM module parameters differ from the arm's aux parameters")
    loss, tel = mod(ctx.fs_raw, ctx.fq_raw, ctx.s_mask, ctx.q_mask, step=ctx.step)
    ctx.telemetry.update(tel)
    return loss


@hooks.aux("pcm_fg_energy")
def pm13_aux(ctx, params):
    loss, tel = M.fg_energy_loss(ctx.fs_raw, ctx.fq_raw, ctx.s_mask, ctx.q_mask, K=params.get("K", 16),
                                 full=params.get("full", False))
    tel["pm13_loss"] = float(loss.detach())
    ctx.telemetry.update(tel)
    return loss


@hooks.aux("pcm_affinity_ce")
def pm14_aux(ctx, params):
    loss = M.affinity_ce_loss(ctx.fs_raw, ctx.fq_raw, ctx.s_mask, ctx.q_mask, rank=params.get("rank"))
    ctx.telemetry["pm14_loss"] = float(loss.detach())
    return loss


@hooks.scorer("pm14_raw")
def pm14_raw_scorer(qfeat, sfeat, smask, window, mode, sw):
    return M.affinity_logits(qfeat, sfeat, smask, None)


@hooks.scorer("pm14_rank16")
def pm14_rank16_scorer(qfeat, sfeat, smask, window, mode, sw):
    return M.affinity_logits(qfeat, sfeat, smask, 16)


# ------------------------------------------------------------------ amendment pcm-sinkhorn-500 (declared)
# The fold-0 numerical preflight at the 10k fork (scripts/preflight.py, 64 development episodes) found
# the spec's 50-sweep Sinkhorn residual gate (<= 1e-4) failing on 32-53 of 64 episodes for P01-P03 and
# their shams, while the spec's separately named 500-sweep variant (PM10-sweeps500) passed 64/64. Per the
# spec the 50-sweep failure is terminal for those arms (kept as recorded failures under their own IDs).
# Declared amendment: every Sinkhorn PCM arm on the 50-sweep default gets an `-s500` sibling with
# sweeps=500 and otherwise identical switches; comparators and frozen parents are remapped to their own
# `-s500` siblings. Same residual gate, same eps; no adaptive stopping. New IDs, no name reuse.
AMEND_SWEEPS = 500


def _needs_amend(a):
    terms = [t for t in a["switches"].get("aux", ()) if t["name"] == "pcm"]
    return a.get("kind", "train") in ("train", "frozen") and any(
        t["params"]["transport"] == "sinkhorn" and t["params"]["homotopy"] is None
        and int(t["params"]["sweeps"]) == 50 and not t["params"]["unrolled"] for t in terms)


def _amended(a, ids):
    b = {**a, "switches": dict(a["switches"])}
    b["switches"]["aux"] = tuple(
        {**t, "params": {**t["params"], "sweeps": AMEND_SWEEPS}} if t["name"] == "pcm" else t
        for t in a["switches"]["aux"])
    b["comparators"] = [c + "-s500" if c in ids else c for c in a.get("comparators", [])]
    if b.get("parent") in ids:
        b["parent"] = b["parent"] + "-s500"
    b["note"] = (a.get("note", "") + "; amendment pcm-sinkhorn-500: 500 fixed sweeps").lstrip("; ")
    b["amendment"] = "pcm-sinkhorn-500"
    return b


_AMEND_IDS = {k for k, v in ARMS.items() if _needs_amend(v)}
for _k in sorted(_AMEND_IDS):
    ARMS[_k + "-s500"] = _amended(ARMS[_k], _AMEND_IDS)
# PM10-sweeps500 has exactly the switches of P02-s500: one trained cell, the PM10 ID becomes its alias.
ARMS["PM10-sweeps500"] = {**_alias("P02-s500", "PM10 500 sweeps"), "comparators": ["P02", "P02-s500"]}
# PM11-mean (squared mean at the default K=16) is exactly PM02-K16: one trained cell per stream.
ARMS["PM11-mean"] = {**_alias("PM02-K16", "PM11 squared mean"), "comparators": ["P02", "PM02-K16"]}
ARMS["PM11-mean-s500"] = {**_alias("PM02-K16-s500", "PM11 squared mean, 500 sweeps"),
                          "comparators": ["P02-s500", "PM02-K16-s500"]}
