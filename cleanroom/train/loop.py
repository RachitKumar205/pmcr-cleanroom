"""Training: 10k plain-ALP base lineage per fold, then 5k matched continuation per arm (spec §1-2).

Optimizer: SGD lr 1e-3, momentum 0.9, coupled weight decay 5e-4, no dampening/Nesterov; the LR before
completed update k is 1e-3 * 0.95^(k // 1000). Global clipping at norm 10 after assembling all gradients
(unclipped and clipped norms are journaled). Support and query are encoded jointly (batch of two, train-mode
BN). Objective L_base + sum_t lambda_t L_aux,t. match25: lambda = 0.25 ||g0|| / ||ga|| on the shared encoder
(incl. the projection; arm heads, weight decay and clipping excluded), detached, from per-episode gradients
at the same forward state, with a floor of 0.01 * median(positive finite ||ga||) calibrated once per
arm/fold/term on the first 32 frozen eligible auxiliary episodes after the fork (no updates; full model
state incl. BN/memory and RNG restored). ||ga|| = 0 or below the floor gives lambda = 0 exactly; a
non-finite norm is an error. fixed: constant lambda (zero-gradient telemetry, no matching). ramp:
lambda_t = value * min(1, t/5000), t = post-fork update index. clip (P08): lambda*grad(L_aux) is clipped
to that norm over all parameters it reaches before adding the base gradient.

Arms are resolved records from cleanroom.arms (B00 plus explicit overrides). Fresh head parameters are
seeded per fold/arm, get their own optimizer groups without fabricated momentum and use the current LR.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import arms as arm_registry
from ..data import manifest as mf
from ..models.alp import alp_logits
from ..models.arm_model import ArmModel, EpisodeContext
from ..models.encoder import Encoder

LR0, LR_DECAY, LR_STEP, MOM, WD, CLIP = 1e-3, 0.95, 1000, 0.9, 5e-4, 10.0
BASE_UPDATES, CONT_UPDATES, CALIB_EPISODES = 10_000, 5_000, 32
RAMP_UPDATES = 5000
FORK_KEYS = ("fold", "manifest_sha256", "sources")
CKPT_EVERY = 1000


def lr_at(completed):
    return LR0 * LR_DECAY ** (completed // LR_STEP)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=LR0, momentum=MOM, weight_decay=WD, dampening=0, nesterov=False)


def add_head_groups(opt, model, sw):
    """One optimizer group per named head group, after the restored encoder group (no fabricated momentum)."""
    for name, ps in model.head_param_groups().items():
        decay = sw["optim.decay"].get(name, WD)
        if name in sw["optim.decoupled"]:
            decay = 0.0
        opt.add_param_group({"params": ps, "lr": opt.param_groups[0]["lr"], "momentum": MOM,
                             "weight_decay": decay, "dampening": 0, "nesterov": False, "name": name})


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


def _scale_to(gs, max_norm):
    n = _norm(gs)
    return gs if n <= max_norm or n == 0 else [g * (max_norm / n) for g in gs]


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
        """Load a checkpoint and verify it against the run binding: the shared 10k fork must match on fold,
        manifest and sources; a checkpoint written under a stream variant must also match that stream."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        b = ck["binding"]
        if any(b.get(k) != self.binding.get(k) for k in FORK_KEYS):
            raise RuntimeError(f"{path}: run binding differs from the current one")
        if "stream" in b and (b.get("stream"), b.get("stream_sha256")) != (self.binding.get("stream"),
                                                                            self.binding.get("stream_sha256")):
            raise RuntimeError(f"{path}: checkpoint stream differs from the current one")
        return ck

    # ------------------------------------------------------------------ one update (base)
    def update_base(self, model, opt, step, journal):
        ep = self.eps[step]
        if ep["id"] != step:
            raise RuntimeError(f"episode cursor mismatch at {step}")
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        logits, target = forward(model, mf.materialize(ep, self.preps, self.regions))
        l_base = ce_plain(logits, target)
        params = [p for p in model.parameters() if p.requires_grad]
        rec = {"step": step + 1, "episode": ep["id"], "type": ep["type"], "lr": lr_at(step),
               "loss_base": float(l_base.detach()), "q_fg_px": int((target > 0).sum())}
        opt.zero_grad(set_to_none=True)
        l_base.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        rec.update(gn_unclipped=gn, gn_clipped=min(gn, CLIP))
        if not np.isfinite(gn):
            raise FloatingPointError(f"non-finite gradient at step {step + 1}")
        opt.step()
        journal.write(json.dumps(rec) + "\n")
        return rec

    # ------------------------------------------------------------------ one update (arm)
    def update(self, model, opt, step, arm, cal, journal):
        """model: ArmModel; arm: resolved record; cal: {term index: match25 calibration}."""
        sw = arm["switches"]
        ep = self.eps[step]
        if ep["id"] != step:
            raise RuntimeError(f"episode cursor mismatch at {step}")
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ctx = EpisodeContext(ep, step, self.fold, arm["id"], sw)
        ctx.extra["preps"] = self.preps
        model.train_forward(mf.materialize(ep, self.preps, self.regions), ctx)
        l_base = model.base_loss(ctx)
        params = [p for p in model.parameters() if p.requires_grad]
        enc = {id(p) for p in model.encoder_params()}
        enc_mask = [id(p) in enc for p in params]
        rec = {"step": step + 1, "episode": ep["id"], "type": ep["type"], "lr": lr_at(step),
               "loss_base": float(l_base.detach()), "q_fg_px": int((ctx.q_mask > 0).sum())}
        opt.zero_grad(set_to_none=True)
        if not sw["aux"]:
            l_base.backward()
        else:
            g0 = _grads(l_base, params)
            n0 = _norm([g for g, e in zip(g0, enc_mask) if e])
            if not np.isfinite(n0):
                raise FloatingPointError(f"non-finite base gradient norm at step {step + 1}")
            total, terms = g0, []
            for ti, term in enumerate(sw["aux"]):
                l_aux = arm_registry.hooks.AUX[term["name"]](ctx, term.get("params", {}))
                tr = {"name": term["name"], "lam": 0.0, "ga": 0.0, "active": l_aux is not None}
                if l_aux is not None:
                    ga = _grads(l_aux, params)
                    na = _norm([g for g, e in zip(ga, enc_mask) if e])
                    if not np.isfinite(na) or not np.isfinite(float(l_aux.detach())):
                        raise FloatingPointError(f"non-finite aux {term['name']} at step {step + 1}")
                    pol = term["weight"]["policy"]
                    if pol == "match25":
                        lam = 0.0 if na == 0 or na < cal[ti]["floor"] else 0.25 * n0 / na
                    elif pol == "fixed":
                        lam = float(term["weight"]["value"])
                    else:
                        t = step + 1 - BASE_UPDATES
                        lam = float(term["weight"]["value"]) * min(1.0, t / RAMP_UPDATES)
                    contrib = [lam * g for g in ga]
                    if term.get("clip") is not None:
                        tr["contrib_unclipped"] = _norm(contrib)
                        contrib = _scale_to(contrib, float(term["clip"]))
                    total = [a + b for a, b in zip(total, contrib)]
                    tr.update(lam=lam, ga=na, loss=float(l_aux.detach()))
                terms.append(tr)
            for p, g in zip(params, total):
                p.grad = g.detach().clone()
            rec.update(g0=n0, aux=terms)
            if len(terms) == 1:        # flat copies for the common single-term case
                rec.update(lam=terms[0]["lam"], ga=terms[0]["ga"])
                if "loss" in terms[0]:
                    rec["loss_aux"] = terms[0]["loss"]
        gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        rec.update(gn_unclipped=gn, gn_clipped=min(gn, CLIP))
        if not np.isfinite(gn):
            raise FloatingPointError(f"non-finite gradient at step {step + 1}")
        opt.step()
        for g in opt.param_groups:          # CR05 decoupled decay: shrink after the data-gradient step
            if g.get("name") in sw["optim.decoupled"]:
                with torch.no_grad():
                    for p in g["params"]:
                        p.mul_(1 - g["lr"] * WD)
        model.after_update(ctx)
        rec.update({k: v for k, v in ctx.telemetry.items()})
        journal.write(json.dumps(rec) + "\n")
        return rec

    # ------------------------------------------------------------------ calibration
    def calibrate_match25(self, model, arm, ti, start):
        """Floor = 0.01 * median positive finite ||ga|| over the first 32 eligible episodes after `start`."""
        sw, term = arm["switches"], arm["switches"]["aux"][ti]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        rng = rng_state()
        norms, ids = [], []
        params = [p for p in model.parameters() if p.requires_grad]
        enc = {id(p) for p in model.encoder_params()}
        for ep in self.eps[start:]:
            if len(norms) == CALIB_EPISODES:
                break
            ctx = EpisodeContext(ep, ep["id"], self.fold, arm["id"], sw)
            ctx.extra["preps"] = self.preps
            model.train_forward(mf.materialize(ep, self.preps, self.regions), ctx)
            l_aux = arm_registry.hooks.AUX[term["name"]](ctx, term.get("params", {}))
            if l_aux is None:
                continue
            gs = _grads(l_aux, params)
            na = _norm([g for g, p in zip(gs, params) if id(p) in enc])
            if not np.isfinite(na):
                raise FloatingPointError(f"non-finite calibration norm at episode {ep['id']}")
            norms.append(na)
            ids.append(ep["id"])
        model.load_state_dict(state)
        set_rng_state(rng)
        model.zero_grad(set_to_none=True)
        pos = [n for n in norms if n > 0]
        if not pos:
            return {"term": term["name"], "active": False, "floor": float("inf"), "episodes": ids, "norms": norms}
        return {"term": term["name"], "active": True, "floor": 0.01 * float(np.median(pos)),
                "episodes": ids, "norms": norms}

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
        jpath = os.path.join(self.out, "base_journal.jsonl")
        t0, last = time.time(), None
        with open(jpath, "a") as journal:
            for step in range(start, BASE_UPDATES):
                last = self.update_base(model, opt, step, journal)
                if (step + 1) % CKPT_EVERY == 0:
                    journal.flush()
                    self.checkpoint("base", model, opt, step + 1)
                if log_every and (step + 1) % log_every == 0:
                    print(f"[base] {step + 1}/{BASE_UPDATES} loss {last['loss_base']:.4f} "
                          f"{(time.time() - t0) / log_every:.3f}s/it", flush=True)
                    t0 = time.time()
        return model, last

    def build_arm_model(self, arm, enc_state):
        enc = Encoder(coco=False)
        enc.load_state_dict(enc_state)
        seed = int(mf.rng_for(self.fold, "arm", arm_registry.arm_index(arm["id"]) % (2 ** 31)).integers(2 ** 31))
        return ArmModel(enc, arm["switches"], head_seed=seed).to(self.device).train()

    def run_arm(self, arm_id, base_ckpt, resume=None, log_every=100):
        arm = arm_registry.resolve(arm_id)
        if arm["kind"] != "train":
            raise RuntimeError(f"{arm_id} is {arm['kind']}, not a training arm ({arm.get('reason')})")
        clone = arm.get("clone")
        if clone and not resume:
            parent = arm_registry.resolve(clone["parent"])
            src = os.path.join(self.out, parent["id"], f"step{int(clone['at']):05d}.pth")
            ck = self.load(src)
            if ck.get("arm_digest") != arm_registry.digest(parent) or ck["step"] != int(clone["at"]):
                raise RuntimeError(f"{arm_id}: clone source {src} is not {parent['id']} at step {clone['at']}")
        else:
            ck = self.load(resume or base_ckpt)
        model = self.build_arm_model(arm, ck["model"])
        if ck.get("head") is not None:
            model.head.load_state_dict(ck["head"])
        if ck.get("aux_modules"):
            model.aux_modules.load_state_dict(ck["aux_modules"])
        opt = make_optimizer(model.encoder)
        if resume or clone:
            add_head_groups(opt, model, arm["switches"])
            opt.load_state_dict(ck["opt"])
        else:
            opt.load_state_dict(ck["opt"])     # shared momentum slots from the fork
            add_head_groups(opt, model, arm["switches"])
        set_rng_state(ck["rng"])
        with open(os.path.join(self.out, f"{arm_id}_record.json"), "w") as f:
            json.dump({**arm, "digest": arm_registry.digest(arm), "binding": self.binding}, f, indent=1, default=str)
        cal = ck["extra"].get("match25") if (resume or clone) else None
        if clone and not resume:
            with open(os.path.join(self.out, f"{arm_id}_record.json")) as f:
                r = json.load(f)
            r["clone_source"] = {"path": src, "arm": parent["id"], "step": ck["step"], "arm_digest": ck["arm_digest"]}
            with open(os.path.join(self.out, f"{arm_id}_record.json"), "w") as f:
                json.dump(r, f, indent=1, default=str)
        if cal is None:
            cal = {}
            for ti, term in enumerate(arm["switches"]["aux"]):
                if term["weight"]["policy"] == "match25":
                    cal[ti] = self.calibrate_match25(model, arm, ti, BASE_UPDATES)
                    if not cal[ti]["active"]:
                        raise RuntimeError(f"{arm_id}: no positive calibration norm for {term['name']}; inactive")
            if cal:
                with open(os.path.join(self.out, f"{arm_id}_match25.json"), "w") as f:
                    json.dump(cal if len(cal) > 1 else cal[0], f, indent=1)
        if "floor" in cal:              # single-term calibration saved by the first B00/B01 runs
            cal = {0: cal}
        cal = {int(k): v for k, v in cal.items()}
        return self._loop(arm, model, opt, ck["step"], BASE_UPDATES + CONT_UPDATES, cal, log_every)

    def checkpoint_arm(self, arm, model, opt, step, cal):
        path = os.path.join(self.out, arm["id"], f"step{step:05d}.pth")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_save({"model": model.encoder.state_dict(),
                     "head": model.head.state_dict() if model.head is not None else None,
                     "aux_modules": model.aux_modules.state_dict() if len(model.aux_modules) else None,
                     "opt": opt.state_dict(), "step": step, "arm": arm["id"], "arm_digest": arm_registry.digest(arm),
                     "rng": rng_state(), "binding": self.binding,
                     "extra": {"match25": cal} if cal else {}}, path)
        return path

    def _loop(self, arm, model, opt, start, stop, cal, log_every):
        jpath = os.path.join(self.out, f"{arm['id']}_journal.jsonl")
        t0, last = time.time(), None
        with open(jpath, "a") as journal:
            for step in range(start, stop):
                last = self.update(model, opt, step, arm, cal, journal)
                if (step + 1) % CKPT_EVERY == 0:
                    journal.flush()
                    self.checkpoint_arm(arm, model, opt, step + 1, cal)
                if log_every and (step + 1) % log_every == 0:
                    print(f"[{arm['id']}] {step + 1}/{stop} loss {last['loss_base']:.4f} "
                          f"{(time.time() - t0) / log_every:.3f}s/it", flush=True)
                    t0 = time.time()
        return model, last
