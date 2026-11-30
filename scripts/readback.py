"""Stage-1 readback receipts (spec §8 "At readback"): for every scored training arm and fold, account for
planned/executed updates, the bound episode manifest and its hash, distinct source planes/pairs in the 5k
continuation, auxiliary exposure (active / abstained steps, lambda), PCM informative-step, active-sham and
plan-residual rates, terminal checkpoint identity and arm digest, and the expected paired EP2 rows.
Reads journals, manifests and EP2 receipts in place; writes one JSON summary (no images, no predictions).

    python scripts/readback.py --cache /work/data/clean/cache-v2 --runs /work/data/clean/runs \
        --out /work/data/clean/runs/readback.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.data import manifest as mf  # noqa: E402

BASE, STOP = 10000, 15000
EP2_ROWS_PER_FOLD = 16


def load_manifest(cache, fold, stream, memo):
    key = (fold, stream)
    if key not in memo:
        name = "manifest.jsonl" if stream == "default" else f"manifest-{stream}.jsonl"
        path = os.path.join(cache, f"fold{fold}", name)
        eps = [json.loads(ln) for ln in open(path)] if os.path.exists(path) else None
        memo[key] = (eps, mf.digest(eps) if eps is not None else None)
    return memo[key]


def _stats(v):
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def journal_receipt(path, eps):
    by_step, lines, bad = {}, 0, 0
    for ln in open(path):
        lines += 1
        try:
            r = json.loads(ln)
        except ValueError:
            bad += 1
            continue
        by_step[r["step"]] = r          # a resumed job re-runs steps after its last checkpoint: keep the last
    steps = [s for s in by_step if BASE < s <= STOP]
    out = {"planned": STOP - BASE, "executed": len(steps), "last_step": max(steps) if steps else None,
           "missing": (STOP - BASE) - len(steps), "repeated_lines": lines - bad - len(by_step),
           "unparsable_lines": bad, "episode_mismatch": 0, "type_mismatch": 0}
    recs = [by_step[s] for s in sorted(steps)]
    for r in recs:
        if r["episode"] != r["step"] - 1:
            out["episode_mismatch"] += 1
        elif eps is not None and eps[r["episode"]]["type"] != r["type"]:
            out["type_mismatch"] += 1
    out["types"] = {t: sum(r["type"] == t for r in recs) for t in sorted({r["type"] for r in recs})}
    aux = {}
    for r in recs:
        for i, t in enumerate(r.get("aux") or []):
            a = aux.setdefault(i, {"name": t["name"], "steps": 0, "active": 0, "lam": []})
            a["steps"] += 1
            a["active"] += bool(t.get("active", True))
            if t.get("lam") is not None:
                a["lam"].append(t["lam"])
    if not aux and any("lam" in r for r in recs):          # B01-style single FG term journaled flat
        lam = [r["lam"] for r in recs if r.get("lam") is not None]
        aux[0] = {"name": "fg_ce", "steps": len(recs), "active": len(lam), "lam": lam}
    out["aux"] = [{"name": a["name"], "steps": a["steps"], "active_frac": a["active"] / max(a["steps"], 1),
                   "abstained": a["steps"] - a["active"], "lam": _stats(a["lam"])} for _, a in sorted(aux.items())]
    pcm = [r for r in recs if "pcm_loss" in r]
    if pcm:
        sham = [r for r in pcm if "pcm_informative" in r]       # only sham arms journal the shift check
        out["pcm"] = {"steps": len(pcm),
                      "informative_frac": float(np.mean([r["pcm_informative"] for r in sham])) if sham else None,
                      "ref_changed_frac": float(np.mean([(r.get("pcm_ref_diff") or 0) > 0 for r in sham]))
                      if sham else None,
                      "ties_steps": int(sum((r.get("pcm_ties") or 0) > 0 for r in pcm)),
                      "plan_residual_max": max((r.get("pcm_plan_residual") or 0) for r in pcm),
                      "plan_sweeps": sorted({r.get("pcm_plan_sweeps") for r in pcm} - {None}),
                      "k": _stats([r["pcm_k"] for r in pcm if "pcm_k" in r])}
    crr = [r for r in recs if "crr_dq_rel" in r]
    if crr:
        out["crr"] = {"steps": len(crr), "dq_rel": _stats([r["crr_dq_rel"] for r in crr]),
                      "gate_max": _stats([r["crr_gate_max"] for r in crr if "crr_gate_max" in r])}
    out["grad_norm_unclipped"] = _stats([r["gn_unclipped"] for r in recs if "gn_unclipped" in r])
    out["clipped_steps"] = int(sum(r.get("gn_unclipped", 0) > r.get("gn_clipped", 0) for r in recs))
    return out


def _pid(pid):
    """B09 addresses its 2D-region maps as 'fz2d:<pid>': the same physical plane, counted once."""
    return int(str(pid).split(":")[-1])


def sources(eps):
    cont = eps[BASE:STOP]
    planes, pairs = set(), set()
    for e in cont:
        s, q = (_pid(e["support"]["pid"]), e["support"]["plane"]), (_pid(e["query"]["pid"]), e["query"]["plane"])
        planes.update((s, q))
        pairs.add((s, q))
    return {"episodes": len(cont), "distinct_planes": len(planes), "distinct_pairs": len(pairs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    table, memo, out = arm_registry.all_arms(), {}, {"arms": {}, "streams": {}}
    for rows_path in sorted(glob.glob(os.path.join(a.runs, "fold*", "*", "ep2", "rows.json"))):
        arm_dir = os.path.dirname(os.path.dirname(rows_path))
        arm_id, fold = os.path.basename(arm_dir), int(os.path.basename(os.path.dirname(arm_dir))[4:])
        if arm_id not in table:
            continue
        rec = arm_registry.resolve(arm_id)
        stream = rec["switches"]["stream"]
        eps, sha = load_manifest(a.cache, fold, stream, memo)
        got = json.load(open(rows_path))
        bind = got.get("binding", {})
        bound = bind.get("stream_sha256", bind.get("manifest_sha256"))
        r = {"stream": stream, "manifest_sha256": bound, "manifest_hash_ok": bound == sha,
             "checkpoint_step": got.get("step"), "checkpoint_ok": got.get("step") == STOP
             and str(got.get("checkpoint", "")).endswith(f"step{STOP:05d}.pth"),
             "arm_digest_ok": got.get("arm_digest") == arm_registry.digest(rec),
             "ep2_rows": len(got.get("rows", [])), "ep2_rows_expected": EP2_ROWS_PER_FOLD}
        jpath = os.path.join(os.path.dirname(arm_dir), f"{arm_id}_journal.jsonl")
        r["journal"] = journal_receipt(jpath, eps) if os.path.exists(jpath) else None
        out["arms"].setdefault(arm_id, {})[str(fold)] = r
        skey = f"{stream}/fold{fold}"
        if eps is not None and skey not in out["streams"]:
            out["streams"][skey] = {"manifest_sha256": sha, **sources(eps)}
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    os.replace(tmp, a.out)
    print(f"{len(out['arms'])} arms, {sum(len(v) for v in out['arms'].values())} arm-folds -> {a.out}")


if __name__ == "__main__":
    main()
