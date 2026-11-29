"""Frozen per-fold episode manifest (spec §1, "Episode manifest").

One way, one support slice, one query slice per update. Each update is independently SSL with
probability 0.5; realized types, samples and augmentation parameters are drawn once per fold and shared
exactly by every arm. Data-stream draws use their own seed derivation from the design seed 2024.

Random streams (all from SeedSequence(2024, spawn_key=(fold, purpose, ...))):
  * "stream": the Bernoulli episode types, one draw per slot in order (never changed by proposals);
  * "labeled": per labeled slot i, its target, patients, planes and transforms;
  * "ssl": per SSL slot i and proposal k, one joint proposal (patient, region, pair, side, transforms);
  * "s01": reserved for the S01 extra gamma, independent of the proposal loop.

Labeled: uniform seen target in {liver, left kidney, spleen}; two distinct eligible training patients
uniformly without replacement (first = support); in each, a uniform target-positive plane of the
Setting-2 pool. Unchanged by the SSL amendment.

SSL (`ssl-admissibility-v2`, preparation time only): uniform patient -> region -> adjacent pair from the
post-masked >= 200 px pool, support side by a fair coin, transforms drawn. Accepted only if, for every
declared ALP projection, the support has positive FG and BG mass and a qualifying local BG window both
before and after its actual warp, and the actual warped query mask is FG-positive. Otherwise the next
seeded proposal of that slot is tried; 64 rejections stop the build with an error. Rejections are logged.
This samples the proposal distribution conditioned on validity. Every frozen draw is validated again after
geometry; an invalid frozen draw is a data/specification error, never resampled at training time.
"""
import hashlib
import json

import numpy as np
import torch

from ..models.alp import check_banks
from . import augment

DESIGN_SEED = 2024
PURPOSE = {"stream": 1, "model": 2, "arm": 3, "calib": 4, "labeled": 5, "ssl": 6, "s01": 7}
MAX_PROPOSALS = 64
TRAIN_WINDOW = 4
SEEN = (1, 3, 4)


def rng_for(fold, purpose, *extra):
    return np.random.default_rng(np.random.SeedSequence(DESIGN_SEED, spawn_key=(fold, PURPOSE[purpose], *extra)))


def labeled_pools(preps, targets=SEEN):
    """{target: {pid: [plane, ...]}} of Setting-2 eligible target-positive planes."""
    out = {}
    for t in targets:
        pools = {}
        for pid, p in preps.items():
            pos = np.nonzero(p["eligible"] & (p["label"] == t).reshape(p["label"].shape[0], -1).any(1))[0]
            if len(pos):
                pools[pid] = pos.tolist()
        if len(pools) < 2:
            raise ValueError(f"target {t}: fewer than two eligible patients ({sorted(pools)})")
        out[t] = pools
    return out


class AdmissibilityError(RuntimeError):
    pass


def _ssl_proposal(fold, i, k, ssl_pools, ssl_pids):
    rng = rng_for(fold, "ssl", i, k)
    pid = int(ssl_pids[rng.integers(len(ssl_pids))])
    regs = sorted(ssl_pools[pid])
    r = int(regs[rng.integers(len(regs))])
    z = int(ssl_pools[pid][r][rng.integers(len(ssl_pools[pid][r]))])
    sup_first = bool(rng.random() < 0.5)
    return {"id": i, "type": "ssl", "region": r, "proposal": k,
            "support": {"pid": pid, "plane": z if sup_first else z + 1},
            "query": {"pid": pid, "plane": z + 1 if sup_first else z},
            "aug": augment.draw_params(rng)}


def ssl_admissible(ep, preps, regions, modes=("occupancy",), window=TRAIN_WINDOW):
    """None if the proposed SSL episode is admissible, otherwise the first failing reason."""
    raw = episode_views(ep, preps, regions)
    out = augment.apply(raw, ep["aug"])
    for mode in modes:
        why = check_banks(raw["support"][1], window, mode)
        if why:
            return f"support before warp ({mode}): {why}"
        why = check_banks(out["support"][1], window, mode)
        if why:
            return f"support after warp ({mode}): {why}"
    if not (out["query"][1] > 0).any():
        return "query mask empty after warp"
    return None


def build(fold, preps, ssl_pools, regions, n_updates, p_ssl=0.5, modes=("occupancy",)):
    """preps: {pid: prepared training scan}; ssl_pools: {pid: {region: [z, ...]}}; regions: {pid: map}.
    Returns (episodes, rejections)."""
    types = rng_for(fold, "stream")
    lab_pools = labeled_pools(preps)
    ssl_pids = sorted(pid for pid, regs in ssl_pools.items() if regs)
    if not ssl_pids:
        raise ValueError("no valid SSL pool")
    eps, rejected = [], []
    for i in range(n_updates):
        if types.random() < p_ssl:
            for k in range(MAX_PROPOSALS):
                ep = _ssl_proposal(fold, i, k, ssl_pools, ssl_pids)
                why = ssl_admissible(ep, preps, regions, modes)
                if why is None:
                    break
                rejected.append({"id": i, "proposal": k, "pid": ep["support"]["pid"], "region": ep["region"],
                                 "support_plane": ep["support"]["plane"], "query_plane": ep["query"]["plane"],
                                 "aug": ep["aug"], "reason": why})
            else:
                raise AdmissibilityError(f"fold {fold} slot {i}: {MAX_PROPOSALS} SSL proposals rejected")
        else:
            rng = rng_for(fold, "labeled", i)
            t = int(SEEN[rng.integers(len(SEEN))])
            pids = sorted(lab_pools[t])
            a, b = rng.choice(len(pids), size=2, replace=False)
            sp, qp = int(pids[a]), int(pids[b])
            ep = {"id": i, "type": "labeled", "target": t,
                  "support": {"pid": sp, "plane": int(lab_pools[t][sp][rng.integers(len(lab_pools[t][sp]))])},
                  "query": {"pid": qp, "plane": int(lab_pools[t][qp][rng.integers(len(lab_pools[t][qp]))])},
                  "aug": augment.draw_params(rng)}
        eps.append(ep)
    return eps, rejected


def rejection_summary(rejected):
    by_reason, by_patient, slots = {}, {}, {}
    for r in rejected:
        by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
        by_patient[str(r["pid"])] = by_patient.get(str(r["pid"]), 0) + 1
        slots[r["id"]] = slots.get(r["id"], 0) + 1
    return {"n_rejected": len(rejected), "slots_with_rejections": len(slots),
            "max_rejections_in_slot": max(slots.values(), default=0),
            "by_reason": by_reason, "by_patient": by_patient}


def episode_views(ep, preps, regions):
    """Un-augmented (image, binary mask) tensors for the support and query of an episode."""
    views = {}
    for v in ("support", "query"):
        pid, z = ep[v]["pid"], ep[v]["plane"]
        img = torch.from_numpy(preps[pid]["image"][z])
        if ep["type"] == "ssl":
            mask = torch.from_numpy((regions[pid][z] == ep["region"]).astype(np.float32))
        else:
            mask = torch.from_numpy((preps[pid]["label"][z] == ep["target"]).astype(np.float32))
        views[v] = (img, mask)
    return views


def materialize(ep, preps, regions):
    return augment.apply(episode_views(ep, preps, regions), ep["aug"])


def validate(eps, preps, regions, window=TRAIN_WINDOW, modes=("occupancy",)):
    """List of (episode id, reason) for invalid frozen draws (empty means the manifest is valid)."""
    bad = []
    for ep in eps:
        out = materialize(ep, preps, regions)
        for v in ("support", "query"):
            if not (out[v][1] > 0).any():
                bad.append((ep["id"], f"{v} mask empty after geometry"))
        for mode in modes:
            why = check_banks(out["support"][1], window, mode)
            if why:
                bad.append((ep["id"], f"support ({mode}): {why}"))
    return bad


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
