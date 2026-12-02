"""NORM02 pilot (exploratory, post hoc): does intensity standardisation at inference change EP2?

    python scripts/pilot_norm.py --raw .../MR --runs ... --fold 0 --arm B00 --device cuda

Frozen 15k checkpoint of a head-less arm, EP2 support and queries. All transforms act on the z-scored
256x256 volumes, inside an image-only body mask (the supervoxel rule: 255-scaled patient min-max > 10,
largest 8-connected component per plane, holes filled); voxels outside the mask are left unchanged.
  base       EP2 as scored
  hist_body  query body voxels quantile-mapped onto the support volume's body voxels (4096 levels)
  nyul_pair  Nyul-Udupa piecewise-linear map of the query's body landmarks (percentiles 1, 10, ..., 90, 99)
             onto the support volume's landmarks; linear extrapolation beyond the end landmarks
  nyul_pop   the same map, for the support and the query, onto a standard scale: the mean landmarks of the
             fold's training patients (images only)
No label enters any transform. Nothing is trained and no checkpoint is modified. Writes
readouts/NORM02-<arm>/: hist.npz ({variant}_q{pid}_o{organ}_{pos,neg_present,neg_absent}, FP01 bins) and
summary.json (tau = 0 counts per variant/query/organ, landmarks).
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
from cleanroom.data.preprocess import prepare_eval_scan, reproject_margin  # noqa: E402
from cleanroom.data.raw import list_patients, read_patient  # noqa: E402
from cleanroom.data.supervoxel3d import body_mask  # noqa: E402
from cleanroom.eval import fp01  # noqa: E402
from cleanroom.eval.ep2 import ORGANS, counts, support_slice  # noqa: E402
from cleanroom.models.alp import alp_logits  # noqa: E402
from readout_crr import build, ckpt_path  # noqa: E402

VARIANTS = ("base", "hist_body", "nyul_pair", "nyul_pop")
UNSEEN, NQ = 2, 4096
PCTS = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99)


def volume_body(img):
    """Z x H x W image -> boolean body mask, plane by plane, from the patient-wide min-max scaling."""
    lo, hi = float(img.min()), float(img.max())
    g = 255.0 * (img.astype(np.float64) - lo) / (hi - lo)
    return np.stack([body_mask(p) for p in g])


def landmarks(img, body):
    return np.percentile(img[body].astype(np.float64), PCTS)


def piecewise(x, src, ref):
    """Piecewise-linear map sending landmarks src -> ref, extrapolated with the end-segment slopes."""
    src = np.maximum.accumulate(np.asarray(src, dtype=np.float64) + np.arange(len(src)) * 1e-9)
    y = np.interp(x, src, ref)
    lo, hi = x < src[0], x > src[-1]
    y[lo] = ref[0] + (x[lo] - src[0]) * (ref[1] - ref[0]) / (src[1] - src[0])
    y[hi] = ref[-1] + (x[hi] - src[-1]) * (ref[-1] - ref[-2]) / (src[-1] - src[-2])
    return y


def nyul(img, body, ref_lm):
    out = img.astype(np.float64).copy()
    out[body] = piecewise(out[body], landmarks(img, body), ref_lm)
    return out.astype(np.float32)


def hist_body(img, body, ref_vals, nq=NQ):
    """Quantile map of the body voxels of img onto the distribution ref_vals; other voxels unchanged."""
    q = np.linspace(0.0, 1.0, nq)
    x = img[body].astype(np.float64)
    sq, rq = np.quantile(x, q), np.quantile(ref_vals, q)
    sq = np.maximum.accumulate(sq + np.arange(nq) * 1e-9)
    out = img.astype(np.float64).copy()
    out[body] = np.interp(x, sq, rq)
    return out.astype(np.float32)


def three(x):
    return x[:, None].expand(-1, 3, -1, -1)


@torch.no_grad()
def encode(model, vol, dev, batch=16):
    out = []
    for s in range(0, vol.shape[0], batch):
        out.append(model.encoder(three(torch.from_numpy(vol[s:s + batch])).to(dev)))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", default="B00")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rec = arm_registry.resolve(a.arm)
    state = torch.load(ckpt_path(a.runs, a.fold, a.arm), map_location="cpu", weights_only=False)
    dev = torch.device(a.device)
    model = build(rec, state["model"], state.get("head")).to(dev).eval()
    if model.head is not None:
        raise SystemExit("NORM02 is defined for head-less arms only")
    sw = model.sw
    fd = ep2_fold(list_patients(a.raw), a.fold)

    train_lm = []
    for pid in fd["train"]:
        t = prepare_eval_scan(read_patient(a.raw, pid))
        train_lm.append(landmarks(t["image"], volume_body(t["image"])))
        del t
    std_lm = np.mean(train_lm, 0)

    sup = prepare_eval_scan(read_patient(a.raw, fd["support"]))
    zs = {o: support_slice(sup["label_native"], o) for o in ORGANS}
    sbody = volume_body(sup["image"])
    sup_lm, sup_vals = landmarks(sup["image"], sbody), sup["image"][sbody].astype(np.float64)
    fs = {"raw": encode(model, sup["image"], dev), "pop": encode(model, nyul(sup["image"], sbody, std_lm), dev)}

    hists, rows, lms = {}, [], {"standard": std_lm.tolist(), "support": sup_lm.tolist()}
    for pid in fd["queries"]:
        q = prepare_eval_scan(read_patient(a.raw, pid))
        qbody = volume_body(q["image"])
        lms[str(pid)] = landmarks(q["image"], qbody).tolist()
        imgs = {"base": q["image"], "hist_body": hist_body(q["image"], qbody, sup_vals),
                "nyul_pair": nyul(q["image"], qbody, sup_lm), "nyul_pop": nyul(q["image"], qbody, std_lm)}
        for v in VARIANTS:
            fq = encode(model, imgs[v], dev)
            fsv = fs["pop" if v == "nyul_pop" else "raw"]
            for o in ORGANS:
                smask = torch.from_numpy((sup["label"][zs[o]] == o).astype(np.float32)).to(dev)
                margins = []
                for f in fq:
                    lg = alp_logits(f, fsv[zs[o]], smask, sw["eval.window"], sw["alp.mask"],
                                    global_bg=sw["alp.global_bg"])
                    margins.append(reproject_margin((lg[1] - lg[0]).cpu(), q["native_shape"]).numpy())
                m = np.stack(margins).astype(np.float32)
                gt = q["label_native"] == o
                for s, h in fp01.volume_hist(m, gt).items():
                    hists[f"{v}_q{pid}_o{o}_{s}"] = h
                rows.append({"variant": v, "query": pid, "organ": o, **counts(m > 0, gt)})
            del fq

    odir = os.path.join(a.runs, f"fold{a.fold}", "readouts", f"NORM02-{a.arm}")
    os.makedirs(odir, exist_ok=True)
    np.savez_compressed(os.path.join(odir, "hist.npz"), edges=fp01.EDGES, **hists)
    json.dump({"arm": a.arm, "fold": a.fold, "support": fd["support"], "queries": fd["queries"],
               "variants": list(VARIANTS), "percentiles": list(PCTS), "landmarks": lms, "rows": rows},
              open(os.path.join(odir, "summary.json"), "w"), indent=1)
    for v in VARIANTS:
        r = [x for x in rows if x["variant"] == v and x["organ"] == UNSEEN]
        tp, fp, fn = (sum(x[k] for x in r) for k in ("tp", "fp", "fn"))
        print(f"fold {a.fold} {a.arm} {v:10s} RK dice {100 * np.mean([x['dice'] for x in r]):6.2f} "
              f"recall {tp / max(1, tp + fn):.3f} precision {tp / max(1, tp + fp):.3f}")


if __name__ == "__main__":
    main()
