"""Training: 10k plain-ALP base lineage per fold, then 5k matched continuation per arm (spec §1-2).

Optimizer: SGD lr 1e-3, momentum 0.9, coupled weight decay 5e-4, no dampening/Nesterov; the LR before
completed update k is 1e-3 * 0.95^(k // 1000). Global clipping at norm 10 after assembling all gradients
(unclipped and clipped norms are journaled). Support and query are encoded jointly (batch of two, train-mode
BN). Objective L_base + lambda L_aux; for match25, lambda = 0.25 ||g0|| / ||ga|| on the encoder (incl. the
projection), detached, from per-episode gradients at the same forward state, with a floor of
0.01 * median(positive finite ||ga||) calibrated once per arm/fold on the first 32 frozen eligible auxiliary
episodes after the fork (no updates, BN and RNG state restored). ||ga|| = 0 or below the floor gives
lambda = 0 exactly; a non-finite norm is an error.

Arms implemented here: B00 (plain continuation) and B01 (query-foreground CE, match25). Every other knob
is inherited from B00.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..data import manifest as mf
from ..models.alp import alp_logits
from ..models.encoder import Encoder

LR0, LR_DECAY, LR_STEP, MOM, WD, CLIP = 1e-3, 0.95, 1000, 0.9, 5e-4, 10.0
BASE_UPDATES, CONT_UPDATES, CALIB_EPISODES = 10_000, 5_000, 32
ARMS = {"base": {"aux": None}, "B00": {"aux": None}, "B01": {"aux": "fg_ce"}}


def lr_at(completed):
    return LR0 * LR_DECAY ** (completed // LR_STEP)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=LR0, momentum=MOM, weight_decay=WD, dampening=0, nesterov=False)


def three(x):
    return x[None].expand(3, *x.shape)


def forward(model, views, window=4, mode="occupancy"):
    """views from manifest.materialize -> (logits 2 x 256 x 256, query mask)."""
    (s_img, s_mask), (q_img, q_mask) = views["support"], views["query"]
    dev = next(model.parameters()).device
    feats = model(torch.stack([three(s_img), three(q_img)]).to(dev))
    return alp_logits(feats[1], feats[0], s_mask.to(dev), window, mode), q_mask.to(dev)


def ce_plain(logits, target):
    return F.cross_entropy(logits[None], target[None].long())


def fg_ce(logits, target):
    """Sum over query FG pixels of e_i / N_FG (zero, without graph, if the query has no FG)."""
    fg = target > 0
    if not fg.any():
        return None
    return F.cross_entropy(logits.permute(1, 2, 0)[fg], target[fg].long())


def _grads(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return [g if g is not None else torch.zeros_like(p) for g, p in zip(gs, params)]


def _norm(gs):
    return float(torch.stack([(g.float() ** 2).sum() for g in gs]).sum().sqrt())


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state():
    st = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class Trainer:
    def __init__(self, fold, preps, regions, episodes, out_dir, device, binding):
        self.fold, self.preps, self.regions, self.eps = fold, preps, regions, episodes
        self.out, self.device, self.binding = out_dir, device, binding
        os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------ state
    def checkpoint(self, arm, model, opt, step, extra=None):
        path = os.path.join(self.out, arm, f"step{step:05d}.pth")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "arm": arm,
                     "rng": rng_state(), "binding": self.binding, "extra": extra or {}}, path)
        return path

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["binding"] != self.binding:
            raise RuntimeError(f"{path}: run binding differs from the current one")
        return ck

    # ------------------------------------------------------------------ one update
    def update(self, model, opt, step, arm, lam_state, journal):
        ep = self.eps[step]
        if ep["id"] != step:
            raise RuntimeError(f"episode cursor mismatch at {step}")
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        views = mf.materialize(ep, self.preps, self.regions)
        logits, target = forward(model, views)
        l_base = ce_plain(logits, target)
        params = [p for p in model.parameters() if p.requires_grad]
        rec = {"step": step + 1, "episode": ep["id"], "type": ep["type"], "lr": lr_at(step),
               "loss_base": float(l_base.detach()), "q_fg_px": int((target > 0).sum())}
        opt.zero_grad(set_to_none=True)
        if ARMS[arm]["aux"] == "fg_ce":
            l_aux = fg_ce(logits, target)
            g0 = _grads(l_base, params)
            n0 = _norm(g0)
            lam, na = 0.0, 0.0
            if l_aux is not None:
                ga = _grads(l_aux, params)
                na = _norm(ga)
                if not np.isfinite(na) or not np.isfinite(n0):
                    raise FloatingPointError(f"non-finite gradient norm at step {step + 1}")
                lam = 0.0 if na == 0 or na < lam_state["floor"] else 0.25 * n0 / na
                total = [a + lam * b for a, b in zip(g0, ga)]
                rec["loss_aux"] = float(l_aux.detach())
            else:
                total = g0
            for p, g in zip(params, total):
                p.grad = g.detach().clone()
            rec.update(lam=lam, g0=n0, ga=na)
        else:
            l_base.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        rec.update(gn_unclipped=gn, gn_clipped=min(gn, CLIP))
        if not np.isfinite(gn):
            raise FloatingPointError(f"non-finite gradient at step {step + 1}")
        opt.step()
        journal.write(json.dumps(rec) + "\n")
        return rec

    # ------------------------------------------------------------------ calibration
    def calibrate_match25(self, model, start):
        """Floor = 0.01 * median positive finite ||ga|| over the first 32 eligible aux episodes after `start`."""
        bn = {k: v.clone() for k, v in model.state_dict().items() if "running" in k or "num_batches" in k}
        rng = rng_state()
        norms, ids = [], []
        params = [p for p in model.parameters() if p.requires_grad]
        for ep in self.eps[start:]:
            if len(norms) == CALIB_EPISODES:
                break
            logits, target = forward(model, mf.materialize(ep, self.preps, self.regions))
            l_aux = fg_ce(logits, target)
            if l_aux is None:
                continue
            na = _norm(_grads(l_aux, params))
            if not np.isfinite(na):
                raise FloatingPointError(f"non-finite calibration norm at episode {ep['id']}")
            norms.append(na)
            ids.append(ep["id"])
        model.load_state_dict({**model.state_dict(), **bn})
        set_rng_state(rng)
        model.zero_grad(set_to_none=True)
        pos = [n for n in norms if n > 0]
        if not pos:
            return {"active": False, "floor": float("inf"), "episodes": ids, "norms": norms}
        return {"active": True, "floor": 0.01 * float(np.median(pos)), "episodes": ids, "norms": norms}

    # ------------------------------------------------------------------ phases
    def run_base(self, resume=None, log_every=100):
        torch.manual_seed(int(mf.rng_for(self.fold, "model").integers(2 ** 31)))
        model = Encoder().to(self.device).train()
        opt = make_optimizer(model)
        start = 0
        if resume:
            ck = self.load(resume)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            set_rng_state(ck["rng"])
            start = ck["step"]
        return self._loop("base", model, opt, start, BASE_UPDATES, None, log_every)

    def run_arm(self, arm, base_ckpt, resume=None, log_every=100):
        ck = self.load(resume or base_ckpt)
        model = Encoder(coco=False).to(self.device).train()
        model.load_state_dict(ck["model"])
        opt = make_optimizer(model)
        opt.load_state_dict(ck["opt"])     # shared momentum slots from the fork
        set_rng_state(ck["rng"])
        lam_state = ck["extra"].get("match25") if resume else None
        if ARMS[arm]["aux"] == "fg_ce" and lam_state is None:
            lam_state = self.calibrate_match25(model, BASE_UPDATES)
            with open(os.path.join(self.out, f"{arm}_match25.json"), "w") as f:
                json.dump(lam_state, f, indent=1)
            if not lam_state["active"]:
                raise RuntimeError(f"{arm}: no positive calibration norm; the arm is inactive")
        return self._loop(arm, model, opt, ck["step"], BASE_UPDATES + CONT_UPDATES, lam_state, log_every)

    def _loop(self, arm, model, opt, start, stop, lam_state, log_every):
        jpath = os.path.join(self.out, f"{arm}_journal.jsonl")
        t0, last = time.time(), None
        with open(jpath, "a") as journal:
            for step in range(start, stop):
                last = self.update(model, opt, step, arm, lam_state, journal)
                if (step + 1) % 1000 == 0:
                    journal.flush()
                    self.checkpoint(arm, model, opt, step + 1, {"match25": lam_state} if lam_state else None)
                if log_every and (step + 1) % log_every == 0:
                    print(f"[{arm}] {step + 1}/{stop} loss {last['loss_base']:.4f} "
                          f"{(time.time() - t0) / log_every:.3f}s/it", flush=True)
                    t0 = time.time()
        return model, last
