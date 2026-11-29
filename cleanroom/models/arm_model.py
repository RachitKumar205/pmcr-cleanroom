"""Encoder + optional refiner head + scorer for one resolved arm (spec §1-§5), and the base loss L_base.

Training forward (one episode): encode support and query jointly (batch of two, train-mode BN unless
train.freeze=bn_stats), optionally refine (head), score the query with ALP from the (refined) support
(train windows 4x4), and assemble L_base = selected CE + reverse alignment (if on) + Dice (if on).
Auxiliary terms (hooks.AUX) see the EpisodeContext, including the *unrefined* encoder outputs (PCM reads
features before CRR; ALP segmentation reads the CRR outputs).

Evaluation: frozen model; per query slice, the head (if any) refines in eval mode without state writes,
then ALP (eval windows 2x2) or a registered alternative scorer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..arms import hooks
from .alp import alp_logits

TRAIN_WINDOW = 4
SSL_W = (0.05, 1.0)     # loss.ce=ssl_weighted (w_BG, w_FG)
DICE_EPS = 1e-5


def three(x):
    return x[None].expand(3, *x.shape)


class EpisodeContext:
    """Everything one update can see. Attributes are filled by ArmModel.train_forward."""

    def __init__(self, ep, step, fold, arm, sw, training=True):
        self.ep, self.step, self.fold, self.arm, self.sw, self.training = ep, step, fold, arm, sw, training
        self.target_class = (ep or {}).get("target", -1) if (ep or {}).get("type") == "labeled" else -1
        self.extra = {}          # free slot for heads/aux terms (e.g. CRR centroids, PCM diagnostics)
        self.telemetry = {}      # journaled per step (floats/ints/strings only)


class ArmModel(nn.Module):
    def __init__(self, encoder, sw, head_seed=None):
        super().__init__()
        self.encoder, self.sw = encoder, sw
        self.head = None
        if sw["head"] is not None:
            with torch.random.fork_rng(devices=[]):
                if head_seed is not None:
                    torch.manual_seed(head_seed)
                self.head = hooks.HEADS[sw["head"]["name"]](sw["head"].get("params", {}), head_seed)
        # trainable parameters of aux terms (hooks.AUX_MODULES, e.g. PCM heads); empty for B00/B01
        self.aux_modules = nn.ModuleDict()
        for ti, t in enumerate(sw["aux"]):
            if t["name"] in hooks.AUX_MODULES:
                if t["name"] in self.aux_modules:
                    raise ValueError(f"aux module {t['name']} requested twice")
                seed = None if head_seed is None else (int(head_seed) + 1 + ti) % (2 ** 31)
                with torch.random.fork_rng(devices=[]):
                    if seed is not None:
                        torch.manual_seed(seed)
                    self.aux_modules[t["name"]] = hooks.AUX_MODULES[t["name"]](t.get("params", {}), seed)
        if sw["train.freeze"] == "proj":
            self.encoder.proj.weight.requires_grad_(False)

    # ------------------------------------------------------------------ modes
    def train(self, mode=True):
        super().train(mode)
        if mode and self.sw["train.freeze"] == "bn_stats":
            for m in self.encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()        # running statistics frozen, affine parameters still trained
        return self

    def encoder_params(self):
        return [p for p in self.encoder.parameters() if p.requires_grad]

    def head_param_groups(self):
        """{group name: [params]} for the head (ungrouped head parameters go to "head"), then one group per
        aux module, named after its aux term."""
        out = {}
        if self.head is not None:
            named = self.head.param_groups() if hasattr(self.head, "param_groups") else {}
            seen = {id(p) for ps in named.values() for p in ps}
            rest = [p for p in self.head.parameters() if id(p) not in seen and p.requires_grad]
            out = {k: [p for p in v if p.requires_grad] for k, v in named.items()}
            if rest:
                out["head"] = rest
        for name, mod in self.aux_modules.items():
            if name in out:
                raise ValueError(f"aux module group {name} collides with a head group")
            ps = [p for p in mod.parameters() if p.requires_grad]
            if ps:
                out[name] = ps
        return out

    # ------------------------------------------------------------------ training
    def train_forward(self, views, ctx):
        (s_img, s_mask), (q_img, q_mask) = views["support"], views["query"]
        dev = next(self.encoder.parameters()).device
        feats = self.encoder(torch.stack([three(s_img), three(q_img)]).to(dev))
        ctx.s_img, ctx.q_img = s_img.to(dev), q_img.to(dev)
        ctx.s_mask, ctx.q_mask = s_mask.to(dev), q_mask.to(dev)
        ctx.fs_raw, ctx.fq_raw = feats[0], feats[1]
        if self.head is not None:
            ctx.fs, ctx.fq = self.head(ctx.fs_raw, ctx.fq_raw, ctx)
        else:
            ctx.fs, ctx.fq = ctx.fs_raw, ctx.fq_raw
        ctx.logits = alp_logits(ctx.fq, ctx.fs, ctx.s_mask, TRAIN_WINDOW, self.sw["alp.mask"],
                                global_bg=self.sw["alp.global_bg"])
        ctx.model = self
        return ctx

    def base_loss(self, ctx):
        sw, logits, target = self.sw, ctx.logits, ctx.q_mask
        loss = ce_loss(logits, target, ctx, sw)
        ctx.telemetry["loss_ce"] = float(loss.detach())
        if sw["loss.reverse_alignment"]:
            pred = (logits[1] > logits[0]).float().detach()          # hard argmax, ties BG
            rev = alp_logits(ctx.fs, ctx.fq, pred, TRAIN_WINDOW, sw["alp.mask"], global_bg=sw["alp.global_bg"])
            l_rev = F.cross_entropy(rev[None], ctx.s_mask[None].long())
            ctx.telemetry["loss_rev"] = float(l_rev.detach())
            loss = loss + l_rev
        if sw["loss.dice"]:
            l_dice = dice_loss(logits, target)
            ctx.telemetry["loss_dice"] = float(l_dice.detach())
            loss = loss + l_dice
        return loss

    def after_update(self, ctx):
        if self.head is not None and hasattr(self.head, "after_update"):
            with torch.no_grad():
                self.head.after_update(ctx)

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def eval_logits(self, qfeat, sfeat, smask, ctx):
        sw = self.sw
        fs, fq = (self.head(sfeat, qfeat, ctx) if self.head is not None else (sfeat, qfeat))
        if sw["eval.scorer"] == "alp":
            return alp_logits(fq, fs, smask, sw["eval.window"], sw["alp.mask"], global_bg=sw["alp.global_bg"])
        return hooks.SCORERS[sw["eval.scorer"]](fq, fs, smask, sw["eval.window"], sw["alp.mask"], sw)


def ce_loss(logits, target, ctx, sw):
    kind = sw["loss.ce"]
    if kind == "plain":
        return F.cross_entropy(logits[None], target[None].long())
    e = F.cross_entropy(logits[None], target[None].long(), reduction="none")[0]
    y = (target > 0).float()
    if kind == "divided_by_classes":
        return e.mean() / 2
    if kind == "ssl_weighted":
        w = SSL_W[0] + (SSL_W[1] - SSL_W[0]) * y
        return (w * e).sum() / w.sum()
    if kind == "fg_weighted":
        w = 1 + (sw["loss.ce_w"] - 1) * y
        return (w * e).sum() / e.numel()
    if kind == "focal":
        p_y = torch.exp(-e)                         # live p of the true class
        return ((1 - p_y) ** 2 * e).mean()
    if kind in hooks.CE:
        return hooks.CE[kind](logits, target, ctx, sw)
    raise ValueError(f"loss.ce={kind}")


def dice_loss(logits, target):
    """1 - 2 sum p y / (sum p + sum y + 1e-5) over both classes and all image-grid pixels."""
    p = F.softmax(logits, 0)
    y = torch.stack([1 - (target > 0).float(), (target > 0).float()])
    return 1 - 2 * (p * y).sum() / (p.sum() + y.sum() + DICE_EPS)
