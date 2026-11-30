"""Prototype geometry, foreground weighting and consistency arms (spec §5), the T00 labeled-only FG CE
control (spec §6), and the deferred §6 transport / §7 native-grid and validation entries.

All §5 training arms are 5k continuations from the common 10k fork with unchanged ALP inference and
match25 unless stated. Geometry terms read the unrefined encoder outputs (`ctx.fs_raw`, `ctx.fq_raw`).
"""
import torch
import torch.nn.functional as F

from ..data import augment
from ..data import manifest as mf
from ..models import geometry as geo
from . import arm_index, hooks
from .baseline import fg_ce

M25 = {"policy": "match25"}


def _geo(loss, bank, **kw):
    return {"aux": ({"name": "geometry", "params": {"loss": loss, "bank": bank, **kw}, "weight": M25,
                     "clip": None},)}


def _cons(view, sham):
    return {"aux": ({"name": "context_consistency", "params": {"view": view, "sham": sham}, "weight": M25,
                     "clip": None},)}


def _deferred(reason, note):
    return {"switches": {}, "comparators": [], "kind": "deferred", "reason": reason, "note": note}


ARMS = {
    # ---- compactness, bank type and count -------------------------------------------------------------
    "G01": {"switches": _geo("compact", "alp"), "comparators": ["B00", "B01"],
            "note": "compactness to detached ALP FG local+global prototypes"},
    "G02": {"switches": _geo("compact", "raw"), "comparators": ["G01", "B00", "B01"],
            "note": "compactness to every hard-FG unit raw support row (min reducer)"},
    "G03": {"switches": _geo("compact", "sampled", count="alp", seed_key="G03"),
            "comparators": ["G01", "G02"],
            "note": "compactness to exactly ALP-FG-count raw rows, uniform without replacement, episode seed"},
    "G04": {"switches": _geo("compact", "cluster"), "comparators": ["G01", "G02", "G03", "B01"],
            "note": "auto-count: complete-linkage cosine clusters cut .20, all clusters incl. singletons"},
    "G04r": {"switches": _geo("compact", "sampled", count="g04", seed_key="G04r"), "comparators": ["G04"],
             "note": "G04 count control: exactly G04's realized cluster count of sampled raw exemplars"},
    "G05": {"switches": _geo("compact", "balanced4"), "comparators": ["G05r", "B01"],
            "note": "balanced spherical k=4 FG anchors, farthest-center init, 5 capacitated updates"},
    "G05r": {"switches": _geo("compact", "sampled", count=4, seed_key="G05r"), "comparators": ["G05"],
             "note": "G05 fixed-count control: four sampled raw FG exemplars"},
    # ---- FG hard-negative hinge / class-balanced symmetric hinge ----------------------------------------
    "G06a": {"switches": _geo("fg_margin", "alp"), "comparators": ["G01", "B01"],
             "note": "FG hinge .2, ALP FG and ALP BG banks"},
    "G06b": {"switches": _geo("fg_margin", "raw"), "comparators": ["G02", "B01"],
             "note": "FG hinge .2, all raw FG and BG rows"},
    "G06c": {"switches": _geo("fg_margin", "balanced4"), "comparators": ["G05", "B01"],
             "note": "FG hinge .2, balanced four FG and four BG centers"},
    "G07a": {"switches": _geo("sym_margin", "alp"), "comparators": ["G06a"],
             "note": "class-balanced symmetric hinge .2, ALP banks"},
    "G07b": {"switches": _geo("sym_margin", "raw"), "comparators": ["G06b"],
             "note": "class-balanced symmetric hinge .2, all raw rows"},
    "G07c": {"switches": _geo("sym_margin", "balanced4"), "comparators": ["G06c"],
             "note": "class-balanced symmetric hinge .2, balanced four per class"},
    # ---- live support features -------------------------------------------------------------------------
    "G08a": {"switches": _geo("compact", "alp", live=True), "comparators": ["G01"],
             "note": "G01 with live support prototypes"},
    "G08b": {"switches": _geo("compact", "raw", live=True), "comparators": ["G02"],
             "note": "G02 with live support rows"},
    "G08c": _deferred("deferred: the 'selected margin arm' for the live repeat is not selected yet; pick one "
                      "of G06a-c/G07a-c and set live=True", "live-support repeat of a selected margin arm"),
    # ---- simple attraction controls --------------------------------------------------------------------
    "G09a": {"switches": _geo("mean", "mean"), "comparators": ["B01", "G09b"],
             "note": "equal FG/BG attraction to one detached normalized class mean per support class"},
    "G09b": {"switches": _geo("neighbour", "raw"), "comparators": ["B01", "G09a"],
             "note": "soft same-class anatomy-neighbour attraction, sigma .10 normalized FOV, equal FG/BG"},
    # ---- clustered scorer --------------------------------------------------------------------------------
    "G10": {"switches": {"eval.scorer": "g05_centers"}, "comparators": ["B00"], "kind": "frozen",
            "parent": "B00", "note": "inference-only: four G05 centers per class as ALP score banks"},
    "G10t": {"switches": {"loss.ce": "g10_clustered", "eval.scorer": "g05_centers"},
             "comparators": ["B00", "G10"],
             "note": "trained clustered-scorer path: plain CE on four-center logits, detached memberships, "
                     "live means; an episode with < 4 rows in a support class is an error (L_base)"},
    "G11": {"switches": {}, "comparators": ["B00"], "kind": "frozen", "parent": "B00",
            "reason": "needs a multi-donor support driver and development-only mode strata (not in the EP2 "
                      "evaluator); geometry.compose_bank provides exact-count banks",
            "note": "support-composition diagnostics: single vs two-donor bank at equal anchor count"},
    "G11f": {"switches": {}, "comparators": ["B00"], "kind": "frozen", "parent": "B00",
             "note": "frozen support-composition diagnostic (spec/g11f-definition.md): development episodes "
                     "10000-10255, modes fit on 10256-10511; two-donor, prevalence-flatten and missing-mode "
                     "stresses at fixed per-class anchor count; reported apart from EP2"},
    # ---- context / spatial consistency -------------------------------------------------------------------
    "S01": {"switches": _cons("gamma", False), "comparators": ["S01s", "B00", "B01"],
            "note": "query gamma {.7,1.3} consistency to detached ALP anchor scores"},
    "S01s": {"switches": _cons("gamma", True), "comparators": ["S01", "B00", "B01"],
             "note": "S01 active sham: reference rolled by one anchor within each class"},
    "S02": {"switches": _cons("shift", False), "comparators": ["S02s", "B00", "B01"],
            "note": "query 8-px translation consistency on the valid site intersection"},
    "S02s": {"switches": _cons("shift", True), "comparators": ["S02", "B00", "B01"],
             "note": "S02 active sham: rolled reference"},
    # ---- §6 -------------------------------------------------------------------------------------------
    "T00": {"switches": {"aux": ({"name": "fg_ce_labeled", "params": {}, "weight": M25, "clip": None},)},
            "comparators": ["B00", "B01"],
            "note": "labeled-only FG CE: B01's loss and match25, active only on labeled steps"},
}

_NS6 = "not scheduled (spec §6 status)"
for _id, _r, _n in [
    ("T01", "historical: negative control only, not a clean-room arm to schedule or rerun",
     "all-pixel hard-fee cap-and-bin LP, kappa .212"),
    ("T02", _NS6, "uncapped thresholded attraction c < .212"),
    ("T03", _NS6, "unbalanced entropic OT, eps .05, generalized KL"),
    ("T04", _NS6, "exact fixed-mass partial OT, s = .25"),
    ("T05", _NS6, "row-cap-only exact-mass contrast for T04"),
    ("T06a", _NS6, "label-gated same-organ FG, T01 policy"),
    ("T06b", _NS6, "label-gated same-organ FG, T04 policy"),
    ("T07", _NS6, "entropic cap/bin surrogate tau .05"),
    ("T08a", _NS6, "mutual top-16 sparse admissibility, s = .25"),
    ("T08b", _NS6, "union top-16 sparse admissibility, s = .25"),
    ("T09", _NS6, "T04 plus positional cost .10"),
    ("T10", _NS6, "T04 anti-collapse spread floor"),
    ("T11", _NS6 + "; frozen fee/mechanism readout", "frozen fee/mechanism readout"),
    ("T12", _NS6 + "; numerical comparison", "equal-size clipped assignment vs hard-fee LP"),
    ("T13", _NS6 + "; frozen inference comparator", "frozen complete-linkage mode-prototype scorer"),
    ("T14", _NS6 + "; frozen correction-delta diagnostics", "no-CRR/CRR correction-delta diagnostics"),
    ("T15", _NS6, "reversed orientation of T04/T06b"),
    ("N01", "deferred: native ALP (§7), needs its own 10k native base", "native-grid ALP representation"),
    ("N02", "deferred: native sparse appearance, only after graph/memory/solver/gradient feasibility is bound",
     "native T08b"),
    ("N03", "deferred: native non-OT G07 with four farthest-first representatives", "native G07"),
    ("V01", "follow-up: Stage-2 cross-organ/full-setting matrix, if resources permit", "Stage-2 matrix"),
    ("V02", "follow-up: shared-across-arms seed 2025/2026 repeat of a selected set", "seed repeat"),
    ("V03", "deferred: AMOS22 MRI external data/license not acquired or approved", "AMOS22 external"),
    ("V04", "follow-up: frozen fixed-support sensitivity readout over additional donors", "support donors"),
    ("V05", "follow-up: frozen operating-point readout from saved margins", "AUC/AP/equal-FP recall"),
    ("V06", "follow-up: from-start 15k rescue/ramp, only when warranted", "from-start follow-up"),
]:
    ARMS[_id] = _deferred(_r, _n)


# ================================================================================================ hooks
def _fn_fp(ctx, tel):
    with torch.no_grad():
        pred = ctx.logits[1] > ctx.logits[0]
        y = ctx.q_mask > 0
        tel["fn_px"] = int((~pred & y).sum())
        tel["fp_px"] = int((pred & ~y).sum())


def _invalid(ctx, why):
    ctx.telemetry["geo_invalid"] = why
    return None


def _readout(ctx, zfg, zbg, bfg, bbg, ref):
    """Correct-bank distance, correct-minus-wrong margins (FG and BG) and FG anchor usage, detached."""
    tel = ctx.telemetry
    with torch.no_grad():
        zfg, zbg, bfg, bbg = zfg.detach(), zbg.detach(), bfg.detach(), bbg.detach()
        h1, win = geo.nearest(zfg, bfg)
        tel["geo_dist_fg"] = float((2 * (1 - h1)).mean())
        tel["geo_margin_fg"] = float((h1 - geo.nearest(zfg, bbg)[0]).mean())
        tel["geo_fg_anchor_used"] = int(torch.unique(win).numel())
        if zbg.shape[0]:
            h0 = geo.nearest(zbg, bbg)[0]
            tel["geo_dist_bg"] = float((2 * (1 - h0)).mean())
            tel["geo_margin_bg"] = float((h0 - geo.nearest(zbg, bfg)[0]).mean())
        tel["geo_margin_bank"] = ref


@hooks.aux("geometry")
def geometry_aux(ctx, p):
    """§5 geometry terms. params: loss in {compact, fg_margin, sym_margin, mean, neighbour}, bank in
    {alp, raw, sampled, cluster, balanced4, mean}, live (G08), count/seed_key (sampled banks)."""
    loss, kind, live = p["loss"], p["bank"], bool(p.get("live", False))
    mode, tel = ctx.sw["alp.mask"], ctx.telemetry
    _fn_fp(ctx, tel)
    zq = geo.unit(geo.rows(ctx.fq_raw))
    qfg = geo.hard_fg(ctx.q_mask)
    zfg, zbg = zq[qfg], zq[~qfg]
    tel.update(geo_q_fg=int(zfg.shape[0]), geo_q_bg=int(zbg.shape[0]))
    if zfg.shape[0] == 0:
        return _invalid(ctx, "no query FG cell (occupancy > .5)")
    needs_bg = loss in ("fg_margin", "sym_margin", "mean", "neighbour")
    if needs_bg and zbg.shape[0] == 0:
        return _invalid(ctx, "no query BG cell")
    try:
        if loss == "neighbour":
            ufg, ubg, ifg, ibg = geo.class_rows(ctx.fs_raw, ctx.s_mask, live)
            if ufg.shape[0] == 0 or ubg.shape[0] == 0:
                return _invalid(ctx, "no hard support FG or BG row")
            r = geo.site_coords(device=zq.device)
            qidx = torch.arange(zq.shape[0], device=zq.device)
            out = 0.5 * (geo.neighbour_attraction_class(zfg, r[qidx[qfg]], ufg, r[ifg])
                         + geo.neighbour_attraction_class(zbg, r[qidx[~qfg]], ubg, r[ibg]))
            tel.update(geo_n_fg_anchor=int(ufg.shape[0]), geo_n_bg_anchor=int(ubg.shape[0]))
            _readout(ctx, zfg, zbg, ufg, ubg, "raw")
            return out
        kw = {"live": live, "mode": mode}
        if kind == "sampled":
            c = p["count"]
            if c == "alp":
                c = int(geo.alp_banks(ctx.fs_raw.detach(), ctx.s_mask, mode)[0].shape[0])
            elif c == "g04":
                ufg = geo.class_rows(ctx.fs_raw, ctx.s_mask)[0]
                c = len(geo.complete_linkage(ufg.detach().float().cpu().numpy()))
            seed = mf.rng_for(int(ctx.fold), "arm", arm_index(p["seed_key"]) % (2 ** 31), int(ctx.ep["id"]))
            kw.update(count=int(c), rng=seed)
        bfg, ifg = geo.build_bank(kind, ctx.fs_raw, ctx.s_mask, 1, **kw)
        if needs_bg:
            kw.pop("count", None)
            kw.pop("rng", None)
            bbg, ibg = geo.build_bank(kind, ctx.fs_raw, ctx.s_mask, 0, **kw)
    except geo.GeometryError as e:
        return _invalid(ctx, str(e))
    tel.update(geo_n_fg_anchor=ifg["n"], geo_pop_fg=ifg["pop"])
    if "singletons" in ifg:
        tel["geo_fg_singletons"] = ifg["singletons"]
    if needs_bg:
        tel.update(geo_n_bg_anchor=ibg["n"], geo_pop_bg=ibg["pop"])
        ref, rbg = kind, bbg
    else:   # compactness arms: margin readout against the detached ALP BG bank
        ref, rbg = "alp_bg", geo.alp_banks(ctx.fs_raw.detach(), ctx.s_mask, mode)[1]
    _readout(ctx, zfg, zbg, bfg, rbg, ref)
    if loss == "compact":
        return geo.compactness(zfg, bfg)
    if loss == "fg_margin":
        return geo.fg_margin(zfg, bfg, bbg)
    if loss == "sym_margin":
        return geo.sym_margin(zfg, zbg, bfg, bbg)
    if loss == "mean":
        return geo.mean_attraction(zfg, zbg, bfg, bbg)
    raise ValueError(f"geometry loss {loss}")


@hooks.aux("context_consistency")
def context_consistency(ctx, p):
    """S01/S01s (gamma view) and S02/S02s (translation view). Anchors: detached ALP banks of the original
    support from the base forward, ordered [BG..., FG...]; reference: detached base-forward query scores."""
    tel = ctx.telemetry
    _fn_fp(ctx, tel)
    fg, bg = geo.alp_banks(ctx.fs_raw.detach(), ctx.s_mask, ctx.sw["alp.mask"])
    anchors, sizes = torch.cat([bg, fg], 0), (int(bg.shape[0]), int(fg.shape[0]))
    z0 = geo.unit(geo.rows(ctx.fq_raw.detach()))
    if p["view"] == "gamma":
        g = geo.s01_gamma(ctx.fold, ctx.ep["id"])
        xq = augment.gamma(ctx.q_img, g)
        new = orig = torch.arange(z0.shape[0], device=z0.device)
        tel["s_gamma"] = g
    elif p["view"] == "shift":
        dy, dx = geo.s02_shift(ctx.fold, ctx.ep["id"])
        xq = geo.translate(ctx.q_img, dy, dx)
        new, orig = (t.to(z0.device) for t in geo.shift_pairs(dy, dx))
        tel.update(s_dy=dy, s_dx=dx)
    else:
        raise ValueError(p["view"])
    tel.update(s_n_bg_anchor=sizes[0], s_n_fg_anchor=sizes[1], s_sites=int(new.numel()))
    ref = z0[orig] @ anchors.t()
    if p["sham"]:
        ref, changed, per = geo.roll_reference(ref, sizes)
        tel.update(sham_ref_changed=int(changed), sham_bg_changed=int(per[0]), sham_fg_changed=int(per[1]))
        if not changed:
            return _invalid(ctx, "sham reference identical to the true reference (identity is not an active control)")
    z1 = geo.unit(geo.rows(geo.extra_query_features(ctx, xq)))[new]
    return geo.consistency(z1, anchors, ref)


@hooks.aux("fg_ce_labeled")
def fg_ce_labeled(ctx, params):
    """T00: B01's L_FG only on labeled episodes (None on SSL steps, which train L_base unchanged)."""
    if (ctx.ep or {}).get("type") != "labeled":
        return None
    return fg_ce(ctx, params)


@hooks.ce("g10_clustered")
def g10_clustered_ce(logits, target, ctx, sw):
    """G10t base CE: plain CE on four-center-bank logits (detached memberships, live means)."""
    lg = geo.clustered_logits(ctx.fq, ctx.fs, ctx.s_mask, live=True)
    ctx.extra["g10_logits"] = lg
    return F.cross_entropy(lg[None], target[None].long())


@hooks.scorer("g05_centers")
def g05_centers(qfeat, sfeat, smask, window, mode, sw):
    """G10 frozen scorer (window and ALP projection unused: hard occupancy classes, four centers each)."""
    return geo.clustered_logits(qfeat, sfeat, smask, live=False)
