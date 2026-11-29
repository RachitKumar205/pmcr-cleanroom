"""Numerical preflight of training arms on development episodes at the common 10k fork (spec §1 "Before
starting a selected block ... verify data, tensor shapes and loss paths"; §3 P01 "Run numerical preflight
before assigning a slot"). No updates: for each arm, the first N continuation episodes are forwarded through
the arm model and every base/aux loss term is evaluated; any exception (e.g. a Sinkhorn residual-gate
failure, an empty selector or bank) is recorded with its episode ID. Model and RNG state are untouched.

    python scripts/preflight.py --cache /work/data/clean/cache-v2 --runs /work/data/clean/runs --fold 0 \
        --arms P01 P02 P03 --episodes 64 --out /work/data/clean/preflight/fold0.json
"""
import argparse
import json
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.arms import hooks  # noqa: E402
from cleanroom.data import manifest as mf  # noqa: E402
from cleanroom.models.arm_model import EpisodeContext  # noqa: E402
from cleanroom.train.loop import BASE_UPDATES  # noqa: E402
from run import device, trainer  # noqa: E402


def preflight_arm(t, arm_id, base, n):
    arm = arm_registry.resolve(arm_id)
    sw = arm["switches"]
    ck = t.load(base)
    model = t.build_arm_model(arm, ck["model"])
    state = {k: v.clone() for k, v in model.state_dict().items()}
    out = {"arm": arm_id, "digest": arm_registry.digest(arm), "episodes": 0, "failures": [], "aux_none": 0,
           "telemetry_keys": []}
    vals = {}
    for ep in t.eps[BASE_UPDATES:BASE_UPDATES + n]:
        ctx = EpisodeContext(ep, ep["id"], t.fold, arm_id, sw)
        try:
            model.train_forward(mf.materialize(ep, t.preps, t.regions), ctx)
            lb = model.base_loss(ctx)
            if not torch.isfinite(lb):
                raise FloatingPointError("non-finite base loss")
            for term in sw["aux"]:
                la = hooks.AUX[term["name"]](ctx, term.get("params", {}))
                if la is None:
                    out["aux_none"] += 1
                elif not torch.isfinite(la):
                    raise FloatingPointError(f"non-finite aux {term['name']}")
            for k, v in ctx.telemetry.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.setdefault(k, []).append(float(v))
        except Exception as e:  # recorded, never skipped silently
            out["failures"].append({"episode": ep["id"], "type": ep["type"], "error": f"{type(e).__name__}: {e}",
                                    "where": traceback.format_exc(limit=3).splitlines()[-3:]})
        out["episodes"] += 1
    model.load_state_dict(state)
    out["telemetry"] = {k: {"min": min(v), "median": float(np.median(v)), "max": max(v)} for k, v in vals.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = torch.get_rng_state()
    results = []
    by_stream = {}
    for arm_id in a.arms:
        rec = arm_registry.resolve(arm_id)
        by_stream.setdefault((rec["switches"]["stream"], rec["switches"]["alp.mask"]), []).append(arm_id)
    for (stream, mode), ids in by_stream.items():
        t = trainer(a, stream, mode)
        base = os.path.join(t.out, "base", f"step{BASE_UPDATES:05d}.pth")
        for arm_id in ids:
            r = preflight_arm(t, arm_id, base, a.episodes)
            results.append(r)
            print(f"{arm_id}: {r['episodes']} episodes, {len(r['failures'])} failures, aux None {r['aux_none']}"
                  + (f" | first: {r['failures'][0]['error']}" if r["failures"] else ""), flush=True)
    torch.set_rng_state(rng)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"fold": a.fold, "episodes": a.episodes, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
