"""Baseline and shared control arms (spec §2): B00-B12, one resolved ID per listed sweep value; addendum B13
(spec/b13-negative-query.md, post hoc and exploratory).

Switch semantics (cleanroom.models.arm_model):
  B02a/b  loss.ce=fg_weighted: sum_i (1 + (w-1) y_i) e_i / N, N = all 256^2 query pixels (no renormalization)
  B03     loss.ce=focal: mean_i (1 - p_i,y_i)^2 e_i with the live p (gradient through the modulating factor)
  B04     "weighted CE" = loss.ce=ssl_weighted, sum w(y) e / sum w(y), (w_BG, w_FG) = (0.05, 1);
          reverse alignment = detached hard query argmax as support mask, same projection/banks, mean
          unweighted CE on the support, coefficient 1, no empty-mask bypass
  B08a/b  train.freeze=bn_stats (BN layers in eval mode: normalize with the frozen 10k running statistics,
          no updates; affine trained) / proj (final 1x1 projection weight frozen)
  B09, B11, B12a/b, B13 select a continuation-stream manifest variant (cleanroom.data.streams), built by
          scripts/prepare.py --streams; slots 0..9999 equal the default manifest.
"""
import torch.nn.functional as F

from . import hooks
from ..data import streams  # noqa: F401  (registers the B09/B11/B12 stream variants)

M25 = {"policy": "match25"}

ARMS = {
    "B00": {"switches": {}, "comparators": [], "note": "plain ALP continuation of the same 5k stream"},
    "B01": {"switches": {"aux": ({"name": "fg_ce", "params": {}, "weight": M25, "clip": None},)},
            "comparators": ["B00"], "note": "query-FG CE, match25"},
    "B02a": {"switches": {"loss.ce": "fg_weighted", "loss.ce_w": 1.25}, "comparators": ["B00", "B01"],
             "note": "fixed FG pixel weight 1.25, sum/N, no matching or renormalization"},
    "B02b": {"switches": {"loss.ce": "fg_weighted", "loss.ce_w": 2.0}, "comparators": ["B00", "B01"],
             "note": "fixed FG pixel weight 2.0, sum/N, no matching or renormalization"},
    "B03": {"switches": {"loss.ce": "focal"}, "comparators": ["B00"],
            "note": "focal CE gamma 2, no class alpha, live p"},
    "B04a": {"switches": {"loss.ce": "ssl_weighted"}, "comparators": ["B00", "B04b", "B04c"],
             "note": "weighted CE (0.05, 1) only"},
    "B04b": {"switches": {"loss.reverse_alignment": True}, "comparators": ["B00", "B04a", "B04c"],
             "note": "reverse alignment only (plain CE)"},
    "B04c": {"switches": {"loss.ce": "ssl_weighted", "loss.reverse_alignment": True},
             "comparators": ["B00", "B04a", "B04b"], "note": "weighted CE + reverse alignment"},
    "B05": {"switches": {"alp.mask": "bilinear"}, "comparators": ["B00"],
            "note": "bilinear ALP projection for training and evaluation"},
    "B06": {"switches": {"loss.ce": "divided_by_classes"}, "comparators": ["B00"], "note": "plain CE / 2"},
    "B07": {"switches": {"loss.dice": True}, "comparators": ["B00"], "note": "plain CE + micro-Dice, weight 1"},
    "B08a": {"switches": {"train.freeze": "bn_stats"}, "comparators": ["B00"],
             "note": "BN running statistics frozen, affine trainable"},
    "B08b": {"switches": {"train.freeze": "proj"}, "comparators": ["B00"],
             "note": "final projection weights frozen, rest of the encoder trainable"},
    "B09": {"switches": {"stream": "B09"}, "comparators": ["B00"],
            "note": "SSL continuation slots from 2D Felzenszwalb, two views of one plane"},
    "B10": {"switches": {"alp.global_bg": True}, "comparators": ["B00"],
            "note": "global mask-weighted BG prototype appended to the local BG bank"},
    "B11": {"switches": {"stream": "B11"}, "comparators": ["B00"],
            "note": "labeled continuation slots: p=0.10 target-negative in-span query"},
    "B12a": {"switches": {"stream": "B12a"}, "comparators": ["B00"],
             "note": "horizontal flip p=0.5 on the affine view instead of the affine, gamma kept"},
    "B12b": {"switches": {"stream": "B12b"}, "comparators": ["B00"],
             "note": "B00 geometry plus elastic (sigma 5 px, alpha 10 px)"},
    "B13": {"switches": {"stream": "B13"}, "comparators": ["B00"],
            "note": "addendum (post hoc, exploratory): labeled continuation slots p=0.10 target-absent query "
                    "outside the organ span, plain all-background CE"},
}


@hooks.aux("fg_ce")
def fg_ce(ctx, params):
    """L_FG = sum over query FG pixels of e_i / N_FG on labeled and SSL episodes; None without FG."""
    logits, target = ctx.logits, ctx.q_mask
    fg = target > 0
    if not fg.any():
        return None
    return F.cross_entropy(logits.permute(1, 2, 0)[fg], target[fg].long())
