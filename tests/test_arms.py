"""Arm framework: registry, exact equivalence of the generic update with the reference B00/B01 update,
base-loss variants, head parameter groups and evaluation through the arm model."""
import copy
import io

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanroom import arms
from cleanroom.arms import hooks
from cleanroom.data import manifest as mf
from cleanroom.models.arm_model import ArmModel, EpisodeContext, ce_loss, dice_loss
from cleanroom.models.encoder import Encoder
from cleanroom.train import loop
from test_pipeline import _fold_inputs, raw  # noqa: F401  (module fixture)


def test_registry_resolves_b00_b01():
    b00, b01 = arms.resolve("B00"), arms.resolve("B01")
    assert b00["switches"] == arms.DEFAULTS and b00["kind"] == "train"
    assert b01["switches"]["aux"][0]["name"] == "fg_ce" and b01["switches"]["aux"][0]["weight"]["policy"] == "match25"
    assert arms.digest(b00) != arms.digest(b01)
    with pytest.raises(KeyError):
        arms.resolve("NOPE")


def _reference_update(enc, opt, views, aux, floor, step):
    """The original B00/B01 update (first clean-room commit), kept here as the equivalence oracle."""
    for g in opt.param_groups:
        g["lr"] = loop.lr_at(step)
    logits, target = loop.forward(enc, views)
    l_base = loop.ce_plain(logits, target)
    params = [p for p in enc.parameters() if p.requires_grad]
    opt.zero_grad(set_to_none=True)
    if aux:
        fg = target > 0
        l_aux = F.cross_entropy(logits.permute(1, 2, 0)[fg], target[fg].long()) if fg.any() else None
        g0 = loop._grads(l_base, params)
        n0 = loop._norm(g0)
        total = g0
        if l_aux is not None:
            ga = loop._grads(l_aux, params)
            na = loop._norm(ga)
            lam = 0.0 if na == 0 or na < floor else 0.25 * n0 / na
            total = [a + lam * b for a, b in zip(g0, ga)]
        for p, g in zip(params, total):
            p.grad = g.detach().clone()
    else:
        l_base.backward()
    torch.nn.utils.clip_grad_norm_(params, loop.CLIP)
    opt.step()


@pytest.mark.parametrize("arm_id", ["B00", "B01"])
def test_generic_update_matches_reference(raw, arm_id):  # noqa: F811
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 6)
    ep = next(e for e in eps if e["type"] == "labeled")
    torch.manual_seed(0)
    enc = Encoder(coco=False).train()
    ref = copy.deepcopy(enc)
    opt_ref = loop.make_optimizer(ref)
    views = mf.materialize(ep, preps, regions)
    torch.manual_seed(123)          # the COCO ASPP contains Dropout(0.5): same RNG state for both updates
    _reference_update(ref, opt_ref, views, arm_id == "B01", 0.0, ep["id"])

    arm = arms.resolve(arm_id)
    model = ArmModel(enc, arm["switches"]).train()
    opt = loop.make_optimizer(model.encoder)
    loop.add_head_groups(opt, model, arm["switches"])
    t = loop.Trainer(0, preps, regions, eps, "/tmp/unused", torch.device("cpu"), {"fold": 0})
    torch.manual_seed(123)
    rec = t.update(model, opt, ep["id"], arm, {0: {"floor": 0.0}}, io.StringIO())
    for (n, a), b in zip(model.encoder.state_dict().items(), ref.state_dict().values()):
        assert torch.equal(a, b), n
    assert rec["step"] == ep["id"] + 1 and (arm_id == "B00" or rec["lam"] > 0)


def test_ce_variants_and_dice():
    torch.manual_seed(1)
    logits = torch.randn(2, 16, 16, requires_grad=True)
    target = (torch.rand(16, 16) > 0.7).float()
    sw = dict(arms.DEFAULTS)
    plain = ce_loss(logits, target, None, sw)
    assert torch.allclose(plain, F.cross_entropy(logits[None], target[None].long()))
    assert torch.allclose(ce_loss(logits, target, None, {**sw, "loss.ce": "divided_by_classes"}), plain / 2)
    assert torch.allclose(ce_loss(logits, target, None, {**sw, "loss.ce": "fg_weighted", "loss.ce_w": 1.0}), plain)
    w2 = ce_loss(logits, target, None, {**sw, "loss.ce": "fg_weighted", "loss.ce_w": 2.0})
    e = F.cross_entropy(logits[None], target[None].long(), reduction="none")[0]
    assert torch.allclose(w2, (e + e * target).sum() / e.numel())
    assert ce_loss(logits, target, None, {**sw, "loss.ce": "focal"}) < plain
    sw_w = ce_loss(logits, target, None, {**sw, "loss.ce": "ssl_weighted"})
    w = 0.05 + 0.95 * target
    assert torch.allclose(sw_w, (w * e).sum() / w.sum())
    d = dice_loss(logits, target)
    assert 0 <= float(d) <= 1
    perfect = torch.stack([(1 - target) * 50, target * 50])
    assert float(dice_loss(perfect, target)) < 1e-4


class _ToyHead(nn.Module):
    def __init__(self, params, seed):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(1))
        self.k = nn.Parameter(torch.ones(1))
        self.writes = 0

    def param_groups(self):
        return {"crr_graph": [self.g]}

    def forward(self, fs, fq, ctx):
        return fs, fq + self.g * fq + 0 * self.k

    def after_update(self, ctx):
        self.writes += 1


def test_head_groups_reverse_alignment_and_eval(raw):  # noqa: F811
    hooks.HEADS.setdefault("_toy", _ToyHead)
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 6)
    sw = {**arms.DEFAULTS, "head": {"name": "_toy", "params": {}}, "loss.reverse_alignment": True,
          "loss.dice": True, "optim.decay": {"crr_graph": 0.0}}
    model = ArmModel(Encoder(coco=False), sw, head_seed=3).train()
    opt = loop.make_optimizer(model.encoder)
    loop.add_head_groups(opt, model, sw)
    names = [g.get("name") for g in opt.param_groups]
    assert names == [None, "crr_graph", "head"] and opt.param_groups[1]["weight_decay"] == 0.0
    assert all(len(opt.state[p]) == 0 for g in opt.param_groups[1:] for p in g["params"])
    arm = {"id": "_toy", "switches": sw}
    t = loop.Trainer(0, preps, regions, eps, "/tmp/unused", torch.device("cpu"), {"fold": 0})
    ep = next(e for e in eps if e["type"] == "labeled")
    rec = t.update(model, opt, ep["id"], arm, {}, io.StringIO())
    assert {"loss_ce", "loss_rev", "loss_dice"} <= set(rec) and model.head.writes == 1
    assert model.head.g.grad is not None
    model.eval()
    fs = model.encoder(torch.randn(1, 3, 256, 256))[0]
    m = torch.zeros(256, 256)
    m[64:128, 64:128] = 1
    ctx = EpisodeContext({"type": "labeled", "target": 1}, None, 0, None, sw, training=False)
    assert model.eval_logits(fs, fs, m, ctx).shape == (2, 256, 256) and model.head.writes == 1
