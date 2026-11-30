"""Train and score one fold for any registered arm (cleanroom.arms).

    python scripts/run.py base  --cache /work/data/clean/cache --runs /work/data/clean/runs --fold 0
    python scripts/run.py arm   --cache ... --runs ... --fold 0 --arm B01
    python scripts/run.py eval  --raw /work/data/chaos_raw/Train_Sets/MR --runs ... --fold 0 --arm B01

`base` trains the shared 10k plain-ALP lineage (resuming from the latest 1k checkpoint if present);
`arm` forks the 10k state into a 5k continuation; `eval` scores the 15k endpoint under EP2 and writes
rows, saved predictions and receipts. Refuses to run on CPU unless --device cpu is given explicitly.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.data.folds import ep2_fold  # noqa: E402
from cleanroom.data.preprocess import prepare_eval_scan  # noqa: E402
from cleanroom.data.raw import list_patients, read_patient  # noqa: E402
from cleanroom.eval.ep2 import evaluate  # noqa: E402
from cleanroom.models.encoder import Encoder  # noqa: E402
from cleanroom.train.loop import BASE_UPDATES, CKPT_EVERY, CONT_UPDATES, Trainer  # noqa: E402
from cleanroom.data import manifest as mf  # noqa: E402
from cleanroom.models.arm_model import ArmModel  # noqa: E402
from prepare import load_patient  # noqa: E402


def device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise SystemExit("no accelerator; pass --device cpu explicitly to run on CPU")
    return torch.device(name)


def latest(d):
    c = sorted(glob.glob(os.path.join(d, "step*.pth")))
    return c[-1] if c else None


def trainer(a, stream="default", mode="occupancy"):
    fdir = os.path.join(a.cache, f"fold{a.fold}")
    receipt = json.load(open(os.path.join(fdir, "receipt.json")))
    if receipt["invalid"]:
        raise SystemExit("manifest has invalid draws")
    name = "manifest.jsonl" if stream == "default" else f"manifest-{stream}.jsonl"
    eps = [json.loads(line) for line in open(os.path.join(fdir, name))]
    if stream != "default":
        srec = receipt.get("streams", {}).get(stream)
        if srec is None or srec["invalid"]:
            raise SystemExit(f"stream {stream}: no valid variant manifest in the receipt")
        if srec["manifest_sha256"] != mf.digest(eps):
            raise SystemExit(f"stream {stream}: manifest hash differs from the receipt")
    preps, regions = {}, {}
    for pid in receipt["fold"]["train"]:
        preps[pid], regions[pid], _, _ = load_patient(os.path.join(a.cache, "patients", f"{pid}.npz"))
    if stream != "default":
        from cleanroom.data import streams
        preps, regions = streams.inputs_for_run(stream, a.cache, preps, regions)
    if mode != "occupancy":
        chk = receipt.get("projection_checks", {}).get(stream, {}).get(mode)
        if chk is None or chk["invalid"] or chk["manifest_sha256"] != mf.digest(eps):
            raise SystemExit(f"stream {stream}: no clean {mode} projection check in the receipt "
                             f"(run prepare.py --check-projections {mode})")
    binding = {"fold": a.fold, "manifest_sha256": receipt["manifest_sha256"], "sources": receipt["sources"]}
    if stream != "default":      # same 10k fork (binding), continuation stream recorded separately
        binding = {**binding, "stream": stream, "stream_sha256": mf.digest(eps)}
    return Trainer(a.fold, preps, regions, eps, os.path.join(a.runs, f"fold{a.fold}"), device(a.device), binding)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "arm", "eval"])
    ap.add_argument("--cache")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--raw")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", default="B00")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    if a.cmd == "base":
        t = trainer(a)
        t.run_base(resume=latest(os.path.join(t.out, "base")))
    elif a.cmd == "arm":
        rec = arm_registry.resolve(a.arm)
        t = trainer(a, rec["switches"]["stream"], rec["switches"]["alp.mask"])
        base = os.path.join(t.out, "base", f"step{BASE_UPDATES:05d}.pth")
        if not os.path.exists(base):
            raise SystemExit(f"no 10k base checkpoint at {base}")
        res = latest(os.path.join(t.out, a.arm))
        t.run_arm(a.arm, base, resume=res)
    else:
        ck = os.path.join(a.runs, f"fold{a.fold}", a.arm, f"step{BASE_UPDATES + CONT_UPDATES:05d}.pth")
        state = torch.load(ck, map_location="cpu", weights_only=False)
        rec = arm_registry.resolve(a.arm)
        enc = Encoder(coco=False)
        enc.load_state_dict(state["model"])
        model = ArmModel(enc, rec["switches"])
        if state.get("head") is not None:
            model.head.load_state_dict(state["head"])
        if state.get("aux_modules"):
            model.aux_modules.load_state_dict(state["aux_modules"])
        model = model.to(device(a.device))
        fd = ep2_fold(list_patients(a.raw), a.fold)
        sup = prepare_eval_scan(read_patient(a.raw, fd["support"]))
        qs = [prepare_eval_scan(read_patient(a.raw, q)) for q in fd["queries"]]
        rows, preds = evaluate(model, a.fold, sup, qs)
        odir = os.path.join(a.runs, f"fold{a.fold}", a.arm, "ep2")
        os.makedirs(odir, exist_ok=True)
        np.savez_compressed(os.path.join(odir, "predictions.npz"), **preds)
        json.dump({"checkpoint": ck, "step": state["step"], "binding": state["binding"], "arm": rec,
                   "arm_digest": arm_registry.digest(rec), "rows": rows},
                  open(os.path.join(odir, "rows.json"), "w"), indent=1)
        for r in rows:
            print(f"fold {a.fold} q{r['query']} organ {r['organ']}: dice {r['dice']:.4f}")
        prune_intermediate(os.path.dirname(ck), a.arm)


def prune_intermediate(arm_dir, arm_id):
    """After scoring, drop the 11k-14k checkpoints (scoring and frozen readouts use 15k only); keep any
    step another arm clones from (CR06). Keeps /s3 from filling up across the Stage-1 queue."""
    keep = {(c["clone"]["parent"], c["clone"]["at"]) for c in arm_registry.all_arms().values() if c.get("clone")}
    for step in range(BASE_UPDATES + CKPT_EVERY, BASE_UPDATES + CONT_UPDATES, CKPT_EVERY):
        p = os.path.join(arm_dir, f"step{step:05d}.pth")
        if (arm_id, step) not in keep and os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    main()
