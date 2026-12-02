"""CRR and Dice arms (spec §4): endpoint arms C01-C07, stage controls CR02-CR08 (CR06-frozen is a
clone-at-+1k fork of C01 via the registry field "clone"), frozen readouts CR01/CR09 and deferred CR10 TTA.

Head "crr" params: {} = C01 (dynamic kernel, query residual), {"path": "support_query"} = C03,
{"path": "replace"} = C05; every other key is documented in cleanroom.models.crr. One arm ID per listed
value; no Cartesian products. Frozen readouts (kind "frozen") carry the parent whose checkpoint they read
and switches that only change inference (head readout/memory flags), never parameter shapes.
"""
from ..models import crr as _crr  # noqa: F401  (registers head "crr")


def H(**params):
    return {"name": "crr", "params": params}


CE_C = {"loss.ce": "divided_by_classes"}

ARMS = {
    # ------------------------------------------------------------------ endpoint arms
    "C01": {"switches": {"head": H()}, "comparators": ["B00"],
            "note": "default dynamic CRR, query residual, CE only, PCM/Dice off"},
    "C02": {"switches": {"head": H(kernel_mode="static")}, "comparators": ["C01", "B00"],
            "note": "static kernel (constant spatial attention, same residual/gain/init/scale), no graph modulation"},
    "I02-B02b": {"switches": {"head": H(kernel_mode="static"), "loss.ce": "fg_weighted", "loss.ce_w": 2.0},
                 "comparators": ["C02", "B02b", "B00"],
                 "note": "exploratory, post hoc: C02 static kernel trained with the B02b loss (FG pixel weight 2.0)"},
    "C03": {"switches": {"head": H(path="support_query")}, "comparators": ["C01"],
            "note": "support and query refined with the same episode kernel, CE only"},
    "C04": {"switches": {"head": H(path="support_query"), "loss.dice": True},
            "comparators": ["B00", "B07", "C03"],
            "note": "C03 + Dice, PCM off; CRRxDice interaction C04-B07-C03+B00"},
    "C05": {"switches": {"head": H(path="replace")}, "comparators": ["C01"],
            "note": "query replacement (convolution output only), identical Kaiming x.1 kernel init"},
    "C06": {"switches": {"head": H(path="replace"), "loss.dice": True, **CE_C},
            "comparators": ["P11", "C06a", "C06b", "C06c"],
            "note": "C05 + Dice + CE divided by classes, PCM off; no-PCM control for P11"},
    "C06a": {"kind": "deferred", "switches": dict(CE_C), "comparators": ["C06"],
             "reason": "identical switches to B06 (CE/C only); the spec names it B06, reuse that cell",
             "note": "CE/C only"},
    "C06b": {"switches": {"loss.dice": True, **CE_C}, "comparators": ["C06"], "note": "CE/C + Dice, no CRR"},
    "C06c": {"switches": {"head": H(path="replace"), **CE_C}, "comparators": ["C06"],
             "note": "CE/C + replacement CRR, no Dice"},
    "C07": {"switches": {"head": H(op="transformer")}, "comparators": ["C01"],
            "note": "bag-attention Transformer (8-head MHA width 256, post-LN, FFN 256-512-256 ReLU, no dropout) "
                    "replaces the dynamic convolution; query only, live bag"},
    # ------------------------------------------------------------------ CR02 gain / rescaling
    "CR02-g0.1": {"switches": {"head": H(gain=0.1)}, "comparators": ["C01"], "note": "gain .1 (C01 is gain 1)"},
    "CR02-g0.5": {"switches": {"head": H(gain=0.5)}, "comparators": ["C01"], "note": "gain .5 (C01 is gain 1)"},
    "CR02-nox9": {"switches": {"head": H(rescale=False)}, "comparators": ["C01"],
                  "note": "kernel rescaling off: softmax_t without x9, gain fixed at 1"},
    "CR02-nox9-x9read": {"kind": "frozen", "parent": "CR02-nox9", "switches": {"head": H(rescale=True)},
                         "comparators": ["CR02-nox9"],
                         "note": "historical scale diagnostic: frozen CR02-nox9 checkpoint read out with x9 gate"},
    # ------------------------------------------------------------------ CR03 normalization axis
    "CR03-out": {"switches": {"head": H(norm="out")}, "comparators": ["C01", "C02"],
                 "note": "softmax over output channels per (i,t), x256"},
    "CR03-in": {"switches": {"head": H(norm="in")}, "comparators": ["C01", "C02"],
                "note": "softmax over input channels per (o,t), x256"},
    "CR03-joint": {"switches": {"head": H(norm="joint")}, "comparators": ["C01", "C02"],
                   "note": "softmax jointly over (o,i) per tap, x256^2"},
    "CR03-m1": {"switches": {"head": H(gate_terms="m1")}, "comparators": ["C01", "C02"],
                "note": "M1-only gate, spatial normalization"},
    "CR03-m2": {"switches": {"head": H(gate_terms="m2")}, "comparators": ["C01", "C02"],
                "note": "M2-only gate, spatial normalization"},
    # ------------------------------------------------------------------ CR04 graph
    "CR04-bypass": {"switches": {"head": H(graph="bypass")}, "comparators": ["C01"],
                    "note": "B' = B; attention and memory kept"},
    "CR04-shuffle": {"switches": {"head": H(graph="shuffle")}, "comparators": ["C01"],
                     "note": "destination columns of E permuted among valid nodes, seeded per episode"},
    # ------------------------------------------------------------------ CR05 graph decay
    "CR05-wd0": {"switches": {"head": H(), "optim.decay": {"crr_graph": 0.0}}, "comparators": ["C01"],
                 "note": "crr_graph (W1, W2, Wg) weight decay 0"},
    "CR05-decoupled": {"switches": {"head": H(), "optim.decoupled": ("crr_graph",)}, "comparators": ["C01"],
                       "note": "crr_graph decoupled shrink 1 - lr*5e-4 after the data-gradient step"},
    # ------------------------------------------------------------------ CR06 memory
    "CR06-off": {"switches": {"head": H(memory="off")}, "comparators": ["C01"],
                 "note": "memory slots always masked, no writes (denied writes logged)"},
    "CR06-frozen": {"switches": {"head": H(memory="frozen")}, "comparators": ["C01"],
                    "clone": {"parent": "C01", "at": 11000},
                    "note": "frozen-vs-online bank: one common C01 prefix of 1k post-fork updates, the entire "
                            "state cloned at step 11000, then +4k with bank writes disabled (denied writes "
                            "logged); the online branch is C01 itself. The head refuses memory=frozen with an "
                            "empty bank, so a pristine bank is never the control."},
    "CR06-masked": {"kind": "frozen", "parent": "C01", "switches": {"head": H(memory="off")},
                    "comparators": ["C01"], "note": "same-checkpoint inference with all memory slots masked"},
    # ------------------------------------------------------------------ CR07 centroids
    "CR07-seeds": {"switches": {"head": H(centroid_updates=0)}, "comparators": ["C01"],
                   "note": "initial seeds only (0 soft updates), same n"},
    "CR07-pooled": {"switches": {"head": H(centroids="pooled")}, "comparators": ["C01"],
                    "note": "one pooled mean descriptor in one slot"},
    "CR07-n1": {"switches": {"head": H(count="fixed1")}, "comparators": ["C01"],
                "note": "fixed n = 1 with 5 updates"},
    "CR07-bilhard": {"switches": {"head": H(selector="bilinear_hard")}, "comparators": ["C01"],
                     "note": "crr.mask=bilinear_hard: selector bilinear > .5, empty is an error"},
    "CR07-Ncount": {"switches": {"head": H(count="feature")}, "comparators": ["C01"],
                    "note": "count numerator N instead of A_256: n = min(10, N, max(1, floor(N/80)))"},
    # ------------------------------------------------------------------ CR08 init / geometry
    "CR08-dirac": {"switches": {"head": H(init="dirac")}, "comparators": ["C01"],
                   "note": "Dirac identity kernel, query residual"},
    "CR08-dirac-replace": {"switches": {"head": H(init="dirac", path="replace")}, "comparators": ["C05"],
                           "note": "Dirac identity kernel, query replacement"},
    "CR08-nq8": {"switches": {"head": H(nq=8)}, "comparators": ["C01"], "note": "8 query descriptors"},
    "CR08-nq32": {"switches": {"head": H(nq=32)}, "comparators": ["C01"], "note": "32 query descriptors"},
    "CR08-ds128": {"switches": {"head": H(d_s=128)}, "comparators": ["C01"], "note": "D_s = 128"},
    "CR08-ds512": {"switches": {"head": H(d_s=512)}, "comparators": ["C01"], "note": "D_s = 512"},
    "CR08-k1": {"switches": {"head": H(ksize=1)}, "comparators": ["C01"], "note": "1x1 kernel, padding 0, gate x1"},
    "CR08-k5": {"switches": {"head": H(ksize=5)}, "comparators": ["C01"], "note": "5x5 kernel, padding 2, gate x25"},
    # ------------------------------------------------------------------ CR10
    "CR10": {"kind": "deferred", "switches": {"head": H()}, "comparators": [],
             "reason": "optional support-only TTA outside common EP2, not scheduled (spec §4 CR10)",
             "note": "support-only test-time adaptation reference"},
}


def _parent_head(pid):
    return dict(ARMS[pid]["switches"]["head"]["params"])


def _frozen(parent, label, note, **override):
    sw = {k: v for k, v in ARMS[parent]["switches"].items() if k != "head"}
    sw["head"] = H(**{**_parent_head(parent), **override})
    return {f"CR01-{parent}-{label}": {"kind": "frozen", "parent": parent, "switches": sw,
                                       "comparators": [parent, "B00"], "note": note}}


# CR01: same-checkpoint native / static-kernel / no-transform readouts for every CRR endpoint.
_CR01 = {}
for _p in ("C01", "C05", "C06", "C06c"):
    _CR01.update(_frozen(_p, "native", "same dynamic kernel (native) readout", readout="native"))
    _CR01.update(_frozen(_p, "static", "same trained K with constant spatial attention", readout="static"))
    _CR01.update(_frozen(_p, "bypass", "no transform: original encoder features", readout="bypass"))
_CR01.update(_frozen("C02", "native", "native static readout", readout="native"))
_CR01.update(_frozen("C02", "bypass", "no transform: original encoder features", readout="bypass"))
for _p in ("C03", "C04"):
    _CR01.update(_frozen(_p, "native", "same dynamic kernel (native) readout", readout="native"))
    _CR01.update(_frozen(_p, "static-q", "query static kernel, support path held at its dynamic transform",
                         readout="static_query"))
    _CR01.update(_frozen(_p, "bypass-q", "query not transformed, support path held fixed",
                         readout="bypass_query"))
    _CR01.update(_frozen(_p, "bypass-both", "neither support nor query transformed", readout="bypass"))
_CR01.update(_frozen("C07", "native", "native Transformer readout", readout="native"))
_CR01.update(_frozen("C07", "bypass", "no transform: original encoder features", readout="bypass"))
ARMS.update(_CR01)

# CR11 (spec/crr-mechanism-readouts.md): kernel-tap readouts at the frozen C02 (primary) and C01 checkpoints.
_CR11 = {}
for _p in ("C02", "C01"):
    for _lab, _ro, _note in (("center", "taps_center", "centre tap only (a 1x1 residual with the trained centre weights)"),
                             ("neighbors", "taps_neighbors", "the eight off-centre taps only"),
                             ("biasonly", "taps_none", "no taps: the trained bias as a constant residual")):
        _e = _frozen(_p, _lab, _note, readout=_ro)
        _CR11[f"CR11-{_p}-{_lab}"] = next(iter(_e.values()))
ARMS.update(_CR11)

# CR09: frozen same-episode component swap; recipient = parent, donor named at readout time.
for _comp in ("encoder", "proj", "memory"):
    ARMS[f"CR09-{_comp}"] = {
        "kind": "frozen", "parent": "C01", "switches": {"head": H()}, "comparators": ["C01"],
        "note": f"swap only the {_comp} from a shape-compatible donor checkpoint into the recipient "
                "(default recipient C01; donor and recipient given to scripts/readout_crr.py)"}
