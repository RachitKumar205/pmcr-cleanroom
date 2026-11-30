"""Continuation-stream manifest variants (spec §2: B09, B11, B12a, B12b; addendum B13).

Every variant is derived from the frozen default manifest of the fold: slots 0..fork-1 (the shared 10k base
lineage) are copied byte-identically, the Bernoulli episode types are kept for every slot, and only what the
arm declares changes in slots fork..n-1. New randomness comes from purposes distinct from manifest.PURPOSE:
SeedSequence(2024, spawn_key=(fold, STREAM_PURPOSE[name], slot, proposal)).

  B09   SSL slots only: 2D Felzenszwalb regions (supervoxel2d). The patient is the default slot's accepted
        SSL patient (matched patient stream); plane, then region (>= 200 post-masked px) uniform; support and
        query are two views of the same plane with transforms from augment.draw_params. Admissibility is the
        ssl-admissibility-v2 check on the actual proposal, conditioned at preparation time (<= 64 seeded
        proposals per slot, rejections logged). Labeled slots unchanged. The 2D maps are separate inputs:
        episodes address them through the alias pid "fz2d:<pid>" (with_inputs maps the alias to the same
        prepared scan and to the 2D region map), so a run that lacks the 2D inputs fails loudly.
  B11   labeled slots only: with p = 0.10 the query becomes a target-negative plane inside that patient's
        native first-to-last target span intersected with the Setting-2 pool. Target, support (positive,
        unchanged) and transforms are the default slot's; the query patient is uniform among the negative-pool
        patients other than the support patient, then a uniform plane. The stratum population (every seen
        target x every possible support patient) must be feasible, otherwise design validation fails.
        Episodes carry "negative": True; their query mask must be empty (validated as such).
  B13   (spec/b13-negative-query.md) labeled slots only: u from purpose 105; if u < 0.10 the query becomes a
        target-absent eligible plane outside that patient's native first-to-last target span. Query patient
        = the default slot's; if its out-of-span pool is empty, a uniform patient with a non-empty pool other
        than the support patient (counted as "b13_fallback"). Target, support and transforms unchanged.
  B12a  every slot: the default's affine is replaced by a horizontal flip with p = 0.5 on the same (chosen
        affine) view; gamma unchanged.
  B12b  every slot: the default's augmentation plus an elastic field on the affine view (sigma 5 px,
        alpha 10 px, seeded uniform [-1, 1] fields; see augment_ext).
  For B12a/b an SSL slot whose new geometry fails admissibility redraws only the new draw (<= 64 seeded
  proposals, logged); labeled slots are not conditioned (an invalid labeled draw is a validation failure).
"""
import json
import os

import numpy as np

from ..arms import hooks
from . import augment, manifest as mf, supervoxel2d

FORK = 10_000
STREAM_PURPOSE = {"B09": 101, "B11": 102, "B12a": 103, "B12b": 104, "B13": 105}
P_NEG = 0.10
ELASTIC_SIGMA, ELASTIC_ALPHA = 5.0, 10.0
ALIAS = "fz2d:"
NEEDS_2D = ("B09",)


class DesignError(ValueError):
    pass


def rng_ext(fold, name, *extra):
    return np.random.default_rng(np.random.SeedSequence(mf.DESIGN_SEED, spawn_key=(fold, STREAM_PURPOSE[name], *extra)))


def _copy(ep):
    return json.loads(json.dumps(ep))


def _reject(ep, k, why):
    return {"id": ep["id"], "proposal": k, "pid": ep["support"]["pid"], "region": ep.get("region"),
            "support_plane": ep["support"]["plane"], "query_plane": ep["query"]["plane"],
            "aug": ep["aug"], "reason": why}


# ---------------------------------------------------------------------------------------------- inputs
def alias(pid):
    return f"{ALIAS}{pid}"


def with_inputs(name, preps, regions, regions2d=None):
    """Extend {pid: prep}, {pid: 3D map} with the alias entries a stream needs (B09: 2D maps)."""
    if name not in NEEDS_2D:
        return preps, regions
    if regions2d is None:
        raise DesignError(f"stream {name} needs the 2D region maps")
    p, r = dict(preps), dict(regions)
    for pid, m in regions2d.items():
        p[alias(pid)] = preps[pid]
        r[alias(pid)] = m
    return p, r


def fz2d_path(cache, pid):
    return os.path.join(cache, "patients", f"{pid}-fz2d.npz")


def save_fz2d(path, regions2d):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, regions2d=regions2d, rule=supervoxel2d.RULE,
                        params=json.dumps({"scale": supervoxel2d.SCALE, "sigma": supervoxel2d.SIGMA,
                                           "min_size": supervoxel2d.MIN_SIZE}))
    os.replace(tmp, path)


def load_fz2d(cache, pids):
    out = {}
    for pid in pids:
        d = np.load(fz2d_path(cache, pid), allow_pickle=False)
        if str(d["rule"]) != supervoxel2d.RULE:
            raise DesignError(f"{fz2d_path(cache, pid)}: not built under {supervoxel2d.RULE}")
        out[pid] = d["regions2d"]
    return out


def inputs_for_run(name, cache, preps, regions):
    """What scripts/run.py should call for a stream arm after loading the patient caches."""
    if name not in NEEDS_2D:
        return preps, regions
    return with_inputs(name, preps, regions, load_fz2d(cache, [p for p in preps if not isinstance(p, str)]))


# ---------------------------------------------------------------------------------------------- B09
@hooks.stream("B09")
def stream_b09(fold, base, preps, regions, pools, fork=FORK):
    plane_pools = {pid: supervoxel2d.plane_pools(regions[alias(pid)])
                   for pid in preps if not isinstance(pid, str) and alias(pid) in regions}
    eps, rejected = [_copy(e) for e in base[:fork]], []
    for ep in base[fork:]:
        if ep["type"] != "ssl":
            eps.append(_copy(ep))
            continue
        i, pid = ep["id"], ep["support"]["pid"]
        planes = sorted(plane_pools.get(pid, {}))
        if not planes:
            raise DesignError(f"B09 fold {fold} slot {i}: patient {pid} has no 2D region >= "
                              f"{supervoxel2d.MIN_PIXELS} px")
        for k in range(mf.MAX_PROPOSALS):
            rng = rng_ext(fold, "B09", i, k)
            z = int(planes[rng.integers(len(planes))])
            regs = plane_pools[pid][z]
            r = int(regs[rng.integers(len(regs))])
            new = {"id": i, "type": "ssl", "ssl2d": supervoxel2d.RULE, "patient": pid, "region": r, "proposal": k,
                   "support": {"pid": alias(pid), "plane": z}, "query": {"pid": alias(pid), "plane": z},
                   "aug": augment.draw_params(rng)}
            why = mf.ssl_admissible(new, preps, regions)
            if why is None:
                break
            rejected.append(_reject(new, k, why))
        else:
            raise mf.AdmissibilityError(f"B09 fold {fold} slot {i}: {mf.MAX_PROPOSALS} proposals rejected")
        eps.append(new)
    return eps, rejected


# ---------------------------------------------------------------------------------------------- B11
def negative_pools(preps, targets=mf.SEEN):
    """{target: {pid: [plane, ...]}}: eligible target-absent planes inside the native first-to-last
    target-positive span of each patient (span from all native planes, then intersected with eligibility)."""
    out = {}
    for t in targets:
        pools = {}
        for pid, p in preps.items():
            if isinstance(pid, str):
                continue
            lab = p["label"].reshape(p["label"].shape[0], -1)
            pos = (lab == t).any(1)
            idx = np.nonzero(pos)[0]
            if not len(idx):
                continue
            span = np.zeros_like(pos)
            span[idx[0]:idx[-1] + 1] = True
            neg = np.nonzero(span & ~pos & np.asarray(p["eligible"], bool))[0]
            if len(neg):
                pools[pid] = neg.tolist()
        out[t] = pools
    return out


def b11_population(preps):
    """Design check of the common target/fold population: every (seen target, possible support patient)
    stratum needs a patient-disjoint negative query pool. Returns the negative pools."""
    lab, neg = mf.labeled_pools(preps_ints(preps)), negative_pools(preps)
    bad = [(t, sp) for t in mf.SEEN for sp in sorted(lab[t]) if not [q for q in neg[t] if q != sp]]
    if bad:
        raise DesignError(f"B11 infeasible strata (target, support patient): {bad}; negative pools "
                          f"{ {t: sorted(v) for t, v in neg.items()} }")
    return neg


def preps_ints(preps):
    return {k: v for k, v in preps.items() if not isinstance(k, str)}


@hooks.stream("B11")
def stream_b11(fold, base, preps, regions, pools, fork=FORK):
    neg = b11_population(preps)
    eps = [_copy(e) for e in base[:fork]]
    for ep in base[fork:]:
        new = _copy(ep)
        if ep["type"] == "labeled":
            rng = rng_ext(fold, "B11", ep["id"])
            if rng.random() < P_NEG:
                t, sp = ep["target"], ep["support"]["pid"]
                cands = sorted(q for q in neg[t] if q != sp)
                qp = int(cands[rng.integers(len(cands))])
                new["query"] = {"pid": qp, "plane": int(neg[t][qp][rng.integers(len(neg[t][qp]))])}
                new["negative"] = True
        eps.append(new)
    return eps, []


# ---------------------------------------------------------------------------------------------- B13
def outside_pools(preps, targets=mf.SEEN):
    """{target: {pid: [plane, ...]}}: eligible target-absent planes outside the native first-to-last
    target-positive span (span from all native planes; a patient without the target has no pool)."""
    out = {}
    for t in targets:
        pools = {}
        for pid, p in preps.items():
            if isinstance(pid, str):
                continue
            lab = p["label"].reshape(p["label"].shape[0], -1)
            pos = (lab == t).any(1)
            idx = np.nonzero(pos)[0]
            if not len(idx):
                continue
            outside = np.ones_like(pos)
            outside[idx[0]:idx[-1] + 1] = False
            neg = np.nonzero(outside & ~pos & np.asarray(p["eligible"], bool))[0]
            if len(neg):
                pools[pid] = neg.tolist()
        out[t] = pools
    return out


@hooks.stream("B13")
def stream_b13(fold, base, preps, regions, pools, fork=FORK):
    neg = outside_pools(preps)
    eps = [_copy(e) for e in base[:fork]]
    for ep in base[fork:]:
        new = _copy(ep)
        if ep["type"] == "labeled":
            rng = rng_ext(fold, "B13", ep["id"])
            if rng.random() < P_NEG:
                t, sp, qp = ep["target"], ep["support"]["pid"], ep["query"]["pid"]
                if qp not in neg[t]:
                    cands = sorted(q for q in neg[t] if q != sp)
                    if not cands:
                        raise DesignError(f"B13 fold {fold} slot {ep['id']}: no out-of-span negative pool for "
                                          f"target {t} apart from support patient {sp}")
                    qp = int(cands[rng.integers(len(cands))])
                    new["b13_fallback"] = True
                new["query"] = {"pid": qp, "plane": int(neg[t][qp][rng.integers(len(neg[t][qp]))])}
                new["negative"] = True
        eps.append(new)
    return eps, []


# ---------------------------------------------------------------------------------------------- B12
def _b12(name, make_aug):
    def build(fold, base, preps, regions, pools, fork=FORK):
        eps, rejected = [_copy(e) for e in base[:fork]], []
        for ep in base[fork:]:
            new = _copy(ep)
            tries = mf.MAX_PROPOSALS if ep["type"] == "ssl" else 1
            for k in range(tries):
                new["aug"] = make_aug(fold, ep, k)
                if ep["type"] != "ssl":
                    break
                why = mf.ssl_admissible(new, preps, regions)
                if why is None:
                    break
                rejected.append(_reject(new, k, why))
            else:
                raise mf.AdmissibilityError(f"{name} fold {fold} slot {ep['id']}: {tries} proposals rejected")
            if k:
                new["proposal_" + name] = k
            eps.append(new)
        return eps, rejected
    return build


def _flip_aug(fold, ep, k):
    rng = rng_ext(fold, "B12a", ep["id"], k)
    return {"gamma": dict(ep["aug"]["gamma"]),
            "flip": {"view": ep["aug"]["affine"]["view"], "on": bool(rng.random() < 0.5)}}


def _elastic_aug(fold, ep, k):
    return {**_copy(ep["aug"]), "elastic": {"view": ep["aug"]["affine"]["view"], "sigma": ELASTIC_SIGMA,
                                            "alpha": ELASTIC_ALPHA,
                                            "key": [fold, STREAM_PURPOSE["B12b"], ep["id"], k]}}


hooks.stream("B12a")(_b12("B12a", _flip_aug))
hooks.stream("B12b")(_b12("B12b", _elastic_aug))


# ---------------------------------------------------------------------------------------------- checks
def validate(eps, preps, regions, window=mf.TRAIN_WINDOW, modes=("occupancy",)):
    """manifest.validate for positive episodes; a B11/B13 negative episode needs a valid positive support and an
    empty query mask before and after geometry."""
    bad = mf.validate([e for e in eps if not e.get("negative")], preps, regions, window, modes)
    for ep in eps:
        if not ep.get("negative"):
            continue
        raw = mf.episode_views(ep, preps, regions)
        out = augment.apply(raw, ep["aug"])
        if not (out["support"][1] > 0).any():
            bad.append((ep["id"], "support mask empty after geometry"))
        for mode in modes:
            why = mf.check_banks(out["support"][1], window, mode)
            if why:
                bad.append((ep["id"], f"support ({mode}): {why}"))
        if (raw["query"][1] > 0).any() or (out["query"][1] > 0).any():
            bad.append((ep["id"], "negative query has target pixels"))
    return sorted(bad, key=lambda b: b[0])


def check_matched(name, base, eps, fork=FORK):
    """Raise if the variant changes anything outside what the arm declares. Returns the changed slot count."""
    if len(eps) != len(base):
        raise DesignError(f"{name}: {len(eps)} episodes, default has {len(base)}")
    dump = lambda e: json.dumps(e, sort_keys=True)  # noqa: E731
    changed = 0
    for i, (b, e) in enumerate(zip(base, eps)):
        if e["id"] != b["id"] or e["type"] != b["type"]:
            raise DesignError(f"{name} slot {i}: id/type differs from the default")
        same = dump(b) == dump(e)
        if i < fork:
            if not same:
                raise DesignError(f"{name} slot {i}: changed before the fork")
            continue
        changed += not same
        if name == "B09":
            ok = same if b["type"] == "labeled" else e["patient"] == b["support"]["pid"]
        elif name == "B11":
            ok = same or (b["type"] == "labeled" and e.get("negative") and e["target"] == b["target"]
                          and e["support"] == b["support"] and e["aug"] == b["aug"]
                          and e["query"]["pid"] != e["support"]["pid"])
        elif name == "B13":
            ok = same or (b["type"] == "labeled" and e.get("negative") and e["target"] == b["target"]
                          and e["support"] == b["support"] and e["aug"] == b["aug"]
                          and e["query"]["pid"] != e["support"]["pid"]
                          and (e.get("b13_fallback") or e["query"]["pid"] == b["query"]["pid"]))
        else:
            keep = {k: v for k, v in b.items() if k != "aug"}
            ok = ({k: v for k, v in e.items() if k not in ("aug", "proposal_" + name)} == keep
                  and e["aug"]["gamma"] == b["aug"]["gamma"])
            if name == "B12a":
                ok = ok and "affine" not in e["aug"] and e["aug"]["flip"]["view"] == b["aug"]["affine"]["view"]
            else:
                ok = ok and e["aug"]["affine"] == b["aug"]["affine"] and \
                    e["aug"]["elastic"]["view"] == b["aug"]["affine"]["view"]
        if not ok:
            raise DesignError(f"{name} slot {i}: change not declared by the arm")
    return changed


def build_stream(name, fold, base, preps, regions, pools, fork=FORK, regions2d=None):
    """Build, check and validate one variant. Returns (episodes, rejected, invalid, summary)."""
    if name not in hooks.STREAMS:
        raise KeyError(f"stream {name} not registered")
    preps, regions = with_inputs(name, preps, regions, regions2d)
    eps, rejected = hooks.STREAMS[name](fold, base, preps, regions, pools, fork=fork)
    changed = check_matched(name, base, eps, fork)
    bad = validate(eps, preps, regions)
    summary = {"fork": fork, "n": len(eps), "purpose": STREAM_PURPOSE[name], "changed_slots": changed,
               "n_negative": sum(bool(e.get("negative")) for e in eps),
               "flips_on": sum(bool(e["aug"].get("flip", {}).get("on")) for e in eps[fork:]),
               "prefix_sha256": mf.digest(eps[:fork])}
    if name == "B09":
        summary["ssl2d_rule"] = supervoxel2d.RULE
    if name == "B13":
        negs = [e for e in eps[fork:] if e.get("negative")]
        summary["negative_by_target"] = {str(t): sum(e["target"] == t for e in negs) for t in mf.SEEN}
        summary["n_fallback"] = sum(bool(e.get("b13_fallback")) for e in negs)
        summary["distinct_negative_planes"] = len({(e["query"]["pid"], e["query"]["plane"]) for e in negs})
    return eps, rejected, bad, summary
