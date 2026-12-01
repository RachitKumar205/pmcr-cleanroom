"""EP2 evaluation (spec §1, "Common evaluation and validity").

For each organ and fold: list the support patient's organ-positive native axial slices in physical order
and take position n//2 (the later middle when n is even). That one labeled slice conditions the frozen
model for every axial slice of each query volume. No test-time adaptation, no BN updates, no query labels
in prediction. The continuous FG-BG margin is reprojected to the native query grid (half-pixel bilinear)
and thresholded at margin > 0 (ties BG). 3D Dice = 2TP / (2TP + FP + FN); both empty gives 1.
"""
import numpy as np
import torch

from ..data.preprocess import reproject_margin
from ..models.arm_model import EpisodeContext

ORGANS = (1, 2, 3, 4)
EVAL_WINDOW = 2


def support_slice(label_native, organ):
    pos = np.nonzero((label_native == organ).reshape(label_native.shape[0], -1).any(1))[0]
    if len(pos) == 0:
        raise ValueError(f"support has no slice of organ {organ}")
    return int(pos[len(pos) // 2])


def three(x):
    return x[None].expand(3, *x.shape)


@torch.no_grad()
def predict_volume(model, sup, z_sup, organ, qry, batch=16, fold=None, return_margin=False):
    """model: ArmModel (frozen). Returns a native-grid boolean prediction volume and the saved margins'
    summary for one query scan. The head (if any) runs in eval mode with no state writes."""
    dev = next(model.parameters()).device
    s_img = torch.from_numpy(sup["image"][z_sup])
    s_mask = torch.from_numpy((sup["label"][z_sup] == organ).astype(np.float32)).to(dev)
    s_feat = model.encoder(three(s_img)[None].to(dev))[0]
    ctx = EpisodeContext({"type": "labeled", "target": organ}, None, fold, None, model.sw, training=False)
    ctx.s_mask = s_mask
    preds, margins = [], []
    for s in range(0, qry["image"].shape[0], batch):
        q = torch.from_numpy(qry["image"][s:s + batch])
        qf = model.encoder(torch.stack([three(x) for x in q]).to(dev))
        for f in qf:
            lg = model.eval_logits(f, s_feat, s_mask, ctx)
            margin = reproject_margin((lg[1] - lg[0]).cpu(), qry["native_shape"])
            preds.append((margin > 0).numpy())
            if return_margin:
                margins.append(margin.numpy().astype(np.float32))
    if return_margin:
        return np.stack(preds), np.stack(margins)
    return np.stack(preds)


def counts(pred, gt):
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    dice = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "dice": dice}


def slice_split(pred, gt):
    """Predeclared B13 diagnostic (spec/b13-negative-query.md): false positives on target-absent versus
    target-present query slices, and recall. Query labels are used for scoring only."""
    present = gt.reshape(gt.shape[0], -1).any(1)
    fp_slice = np.logical_and(pred, ~gt).reshape(pred.shape[0], -1).sum(1)
    tp = int(np.logical_and(pred, gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    return {"n_slices": int(len(present)), "n_absent_slices": int((~present).sum()),
            "fp_absent": int(fp_slice[~present].sum()), "fp_present": int(fp_slice[present].sum()),
            "absent_slices_with_fp": int((fp_slice[~present] > 0).sum()),
            "recall": None if tp + fn == 0 else tp / (tp + fn)}


def evaluate(model, fold, support, queries, unseen=2, keep_margins=False):
    """support/queries: prepared eval scans (preprocess.prepare_eval_scan). Returns (rows, predictions), or
    (rows, predictions, margins) when keep_margins (FP01, spec/crr-mechanism-readouts.md)."""
    model.eval()
    rows, preds, margins = [], {}, {}
    for organ in ORGANS:
        z = support_slice(support["label_native"], organ)
        for q in queries:
            out = predict_volume(model, support, z, organ, q, fold=fold, return_margin=keep_margins)
            pred = out[0] if keep_margins else out
            if keep_margins:
                margins[f"q{q['pid']}_o{organ}"] = out[1]
            c = counts(pred, q["label_native"] == organ)
            rows.append({"fold": fold, "query": q["pid"], "organ": organ, "seen": organ != unseen,
                         "support": support["pid"], "support_slice": z,
                         "support_stem": support["stems"][z], "n_slices": int(pred.shape[0]), **c})
            preds[f"q{q['pid']}_o{organ}"] = pred
    if keep_margins:
        return rows, preds, margins
    return rows, preds
