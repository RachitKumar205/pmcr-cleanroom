"""Frozen EP2 readouts: CRR (spec §4 CR01, CR02 x9 readout, CR06 masked memory, CR09 component swaps) and any
other frozen arm scored under EP2 with its own inference switches (G10 clustered scorer, PM14 inference
scorers). Non-EP2 diagnostics (PM02-scoring, PM03-support_only, PM12, G11) are in scripts/diagnostics.py.

    python scripts/readout_crr.py --raw .../MR --runs ... --fold 0 --arm CR01-C01-bypass
    python scripts/readout_crr.py --raw .../MR --runs ... --fold 0 --arm CR09-memory --donor C05 [--recipient C01]

Loads the parent's (or recipient's) frozen 15k checkpoint, builds the model with the readout arm's switches
(inference-only flags; parameter shapes are the parent's), optionally swaps one component from a donor
checkpoint (CR09: encoder = all encoder tensors except the 1x1 projection, proj = the projection only,
memory = the CRR class-memory buffers), and scores EP2. Nothing is trained and no checkpoint is modified.
"""
import argparse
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
from cleanroom.eval import fp01  # noqa: E402
from cleanroom.eval.ep2 import evaluate  # noqa: E402
from cleanroom.models.arm_model import ArmModel  # noqa: E402
from cleanroom.models.encoder import Encoder  # noqa: E402
from cleanroom.train.loop import BASE_UPDATES, CONT_UPDATES  # noqa: E402

MEM_KEYS = ("mem", "mem_valid", "mem_writes")


def ckpt_path(runs, fold, arm_id):
    return os.path.join(runs, f"fold{fold}", arm_id, f"step{BASE_UPDATES + CONT_UPDATES:05d}.pth")


def swap(state, donor, comp):
    enc, head = dict(state["model"]), dict(state["head"] or {})
    if comp == "proj":
        enc["proj.weight"] = donor["model"]["proj.weight"]
    elif comp == "encoder":
        for k, v in donor["model"].items():
            if not k.startswith("proj."):
                enc[k] = v
    elif comp == "memory":
        if donor.get("head") is None:
            raise SystemExit("donor has no CRR head / class memory")
        for k in MEM_KEYS:
            if donor["head"][k].shape != head[k].shape:
                raise SystemExit(f"memory buffer {k} is not shape-compatible")
            head[k] = donor["head"][k]
    else:
        raise SystemExit(comp)
    return enc, head


def build(rec, enc_state, head_state):
    enc = Encoder(coco=False)
    enc.load_state_dict(enc_state)
    model = ArmModel(enc, rec["switches"])
    if model.head is not None:
        model.head.load_state_dict(head_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--recipient")
    ap.add_argument("--donor")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hist", action="store_true",
                    help="also write FP01 margin histograms (spec/crr-mechanism-readouts.md); with --hist a "
                         "trained arm (e.g. B00, C01, C02) may be named and is scored at its own checkpoint")
    a = ap.parse_args()
    rec = arm_registry.resolve(a.arm)
    trained = rec["kind"] == "train"
    if trained and not a.hist:
        raise SystemExit(f"{a.arm} is a trained arm; only FP01 (--hist) re-scores trained arms")
    if rec["kind"] not in ("frozen", "train"):
        raise SystemExit(f"{a.arm} is {rec['kind']}, not a frozen readout")
    recipient = a.recipient or (a.arm if trained else rec["parent"])
    state = torch.load(ckpt_path(a.runs, a.fold, recipient), map_location="cpu", weights_only=False)
    if a.arm.startswith("CR09-"):
        if not a.donor:
            raise SystemExit("CR09 needs --donor")
        donor = torch.load(ckpt_path(a.runs, a.fold, a.donor), map_location="cpu", weights_only=False)
        enc_state, head_state = swap(state, donor, a.arm.split("-", 1)[1])
        rec = {**rec, "switches": arm_registry.resolve(recipient)["switches"]}
    else:
        enc_state, head_state = state["model"], state.get("head")   # B00/B01 checkpoints carry no head
    model = build(rec, enc_state, head_state).to(torch.device(a.device))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fd = ep2_fold(list_patients(a.raw), a.fold)
    sup = prepare_eval_scan(read_patient(a.raw, fd["support"]))
    qs = [prepare_eval_scan(read_patient(a.raw, q)) for q in fd["queries"]]
    out = evaluate(model, a.fold, sup, qs, keep_margins=a.hist)
    rows, preds = out[0], out[1]
    after = model.state_dict()
    if any(not torch.equal(before[k], after[k]) for k in before):
        raise RuntimeError("frozen readout mutated model state")
    tag = a.arm if not a.donor else f"{a.arm}-from-{a.donor}-into-{recipient}"
    if trained:
        tag = f"FP01-{a.arm}"
    odir = os.path.join(a.runs, f"fold{a.fold}", "readouts", tag)
    os.makedirs(odir, exist_ok=True)
    np.savez_compressed(os.path.join(odir, "predictions.npz"), **preds)
    if a.hist:
        margins, hist = out[2], {}
        labels = {q["pid"]: q["label_native"] for q in qs}
        for r in rows:
            key = f"q{r['query']}_o{r['organ']}"
            hs = fp01.volume_hist(margins[key], labels[r["query"]] == r["organ"])
            fp01.check_against_row(hs, r)
            for s, h in hs.items():
                hist[f"{key}_{s}"] = h
        np.savez_compressed(os.path.join(odir, "fp01_hist.npz"), edges=fp01.EDGES, **hist)
    json.dump({"arm": rec, "arm_digest": arm_registry.digest(rec), "recipient": recipient, "donor": a.donor,
               "checkpoint": ckpt_path(a.runs, a.fold, recipient), "step": state["step"],
               "binding": state["binding"], "rows": rows}, open(os.path.join(odir, "rows.json"), "w"), indent=1)
    for r in rows:
        print(f"fold {a.fold} q{r['query']} organ {r['organ']}: dice {r['dice']:.4f}")


if __name__ == "__main__":
    main()
