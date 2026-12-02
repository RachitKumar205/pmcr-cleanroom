"""CAL01 (spec/cal01-dev-calibration.md): development margins for a frozen trained arm, plus per-organ-label
margin histograms on the EP2 queries.

    python scripts/calibrate_dev.py --raw .../MR --runs ... --fold 0 --arm B00 --device cpu

Development: the fold's training patients, seen organs only (liver 1, left kidney 3, spleen 4), each scored
like an EP2 query (same checkpoint, support patient and support slice, whole volume, native grid). No
right-kidney label and no EP2 query label is read on the development side. Writes, under
readouts/CAL01-<arm>/:
  dev_hist.npz    d{pid}_o{organ}_{pos,neg_present,neg_absent} (FP01 bins)
  query_lab.npz   q{pid}_o{organ}_lab{k}: margins of organ `organ` over voxels labelled k (k = 0..4)
  manifest.json   patients, organs, checkpoint, and the tau = 0 query counts (checked against FP01 rows)
Nothing is trained and no checkpoint is modified. The threshold itself is chosen in scripts/cal01_analysis.py.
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
from cleanroom.eval.ep2 import ORGANS, counts, predict_volume, support_slice  # noqa: E402
from readout_crr import build, ckpt_path  # noqa: E402

SEEN = (1, 3, 4)
LABELS = (0, 1, 2, 3, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    rec = arm_registry.resolve(a.arm)
    if rec["kind"] != "train":
        raise SystemExit(f"{a.arm} is not a trained arm")
    state = torch.load(ckpt_path(a.runs, a.fold, a.arm), map_location="cpu", weights_only=False)
    model = build(rec, state["model"], state.get("head")).to(torch.device(a.device)).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fd = ep2_fold(list_patients(a.raw), a.fold)
    sup = prepare_eval_scan(read_patient(a.raw, fd["support"]))
    zs = {o: support_slice(sup["label_native"], o) for o in ORGANS}

    dev = {}
    for pid in fd["train"]:
        d = prepare_eval_scan(read_patient(a.raw, pid))
        for o in SEEN:
            _, m = predict_volume(model, sup, zs[o], o, d, fold=a.fold, return_margin=True)
            for s, h in fp01.volume_hist(m, d["label_native"] == o).items():
                dev[f"d{pid}_o{o}_{s}"] = h
        del d

    lab, qcounts = {}, []
    for pid in fd["queries"]:
        q = prepare_eval_scan(read_patient(a.raw, pid))
        for o in ORGANS:
            pred, m = predict_volume(model, sup, zs[o], o, q, fold=a.fold, return_margin=True)
            for k in LABELS:
                lab[f"q{pid}_o{o}_lab{k}"] = np.bincount(fp01.bin_index(m[q["label_native"] == k]),
                                                         minlength=fp01.NBINS).astype(np.int64)
            qcounts.append({"query": pid, "organ": o, **counts(pred, q["label_native"] == o)})

    after = model.state_dict()
    if any(not torch.equal(before[k], after[k]) for k in before):
        raise RuntimeError("frozen readout mutated model state")
    odir = os.path.join(a.runs, f"fold{a.fold}", "readouts", f"CAL01-{a.arm}")
    os.makedirs(odir, exist_ok=True)
    np.savez_compressed(os.path.join(odir, "dev_hist.npz"), edges=fp01.EDGES, **dev)
    np.savez_compressed(os.path.join(odir, "query_lab.npz"), edges=fp01.EDGES, **lab)
    json.dump({"arm": a.arm, "fold": a.fold, "support": fd["support"], "support_slices": zs,
               "dev_patients": fd["train"], "dev_organs": list(SEEN), "queries": fd["queries"],
               "checkpoint": ckpt_path(a.runs, a.fold, a.arm), "step": state["step"],
               "device": a.device, "query_counts_tau0": qcounts},
              open(os.path.join(odir, "manifest.json"), "w"), indent=1)
    print(f"fold {a.fold} {a.arm}: {len(dev) // 3} development volume-organs, {len(qcounts)} query rows")


if __name__ == "__main__":
    main()
