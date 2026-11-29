"""Adaptive local prototype (ALP) head, spec §1 "Encoder, ALP and switches".

* Mask projection to the 32x32 grid: `occupancy` (default) averages each aligned 8x8 image block;
  `bilinear` is a half-pixel soft bilinear downsample. BG weight is 1 - m. Positive FG and BG mass required.
* Banks: non-overlapping w x w feature windows (w=4 train, 2 eval); a window joins class c's bank when
  its mean class weight is strictly > 0.95 (unweighted window mean feature). The FG global prototype
  sum(m x)/sum(m) is always appended. BG bank is local only; an empty BG bank is an error.
* Score: d_a = 20 cos(z, a) with x / max(||x||, 1e-4); class logit = sum_a softmax_a(d) d_a; logits are
  upsampled half-pixel bilinear to the image grid; class order [BG, FG].
"""
import torch
import torch.nn.functional as F

THRESH, SCALE, EPS = 0.95, 20.0, 1e-4


class BankError(RuntimeError):
    pass


def project(mask, mode="occupancy", grid=32):
    """mask: ... x H x W in {0,1} -> ... x grid x grid weights."""
    m = mask.float()
    shp = m.shape
    m = m.reshape(-1, 1, *shp[-2:])
    if mode == "occupancy":
        k = shp[-1] // grid
        out = F.avg_pool2d(m, k)
    elif mode == "bilinear":
        out = F.interpolate(m, size=(grid, grid), mode="bilinear", align_corners=False)
    else:
        raise ValueError(mode)
    return out.reshape(*shp[:-2], grid, grid)


def _windows(x, w):
    """x: C x h x w -> (h/w * w/w) x C window means."""
    C = x.shape[0]
    return F.avg_pool2d(x[None], w)[0].reshape(C, -1).t()


def banks(feat, m, window, global_bg=False):
    """feat: D x h x w, m: h x w FG weight. Returns (fg_bank, bg_bank) as n x D. global_bg (B10) appends the
    mask-weighted global BG prototype sum((1-m) x)/sum(1-m) to the local BG windows (not a fallback: an
    empty local BG bank is still an error)."""
    fg_mass, bg_mass = m.sum(), (1 - m).sum()
    if not (fg_mass > 0 and bg_mass > 0):
        raise BankError(f"projected mask has FG mass {float(fg_mass):.3g}, BG mass {float(bg_mass):.3g}")
    occ = _windows(m[None], window)[:, 0]
    fx = _windows(feat, window)
    fg_glob = (feat * m).sum((1, 2)) / fg_mass
    fg = torch.cat([fx[occ > THRESH], fg_glob[None]], 0)
    bg = fx[(1 - occ) > THRESH]
    if bg.shape[0] == 0:
        raise BankError("empty BG bank")
    if global_bg:
        bg = torch.cat([bg, ((feat * (1 - m)).sum((1, 2)) / bg_mass)[None]], 0)
    return fg, bg


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def class_logit(q, bank):
    """q: N x D query features, bank: n x D -> N logits."""
    d = SCALE * _unit(q) @ _unit(bank).t()
    return (F.softmax(d, dim=1) * d).sum(1)


def alp_logits(qfeat, sfeat, smask, window, mode="occupancy", out_size=256, global_bg=False):
    """qfeat, sfeat: D x h x w; smask: H x W binary support mask -> 2 x out x out logits [BG, FG]."""
    D, h, w = qfeat.shape
    m = project(smask, mode, h)
    fg, bg = banks(sfeat, m, window, global_bg)
    q = qfeat.reshape(D, -1).t()
    lg = torch.stack([class_logit(q, bg), class_logit(q, fg)]).reshape(2, h, w)
    return F.interpolate(lg[None], size=(out_size, out_size), mode="bilinear", align_corners=False)[0]


def check_banks(smask, window=4, mode="occupancy", grid=32):
    """Bank preflight from the mask alone (used to validate frozen episodes)."""
    m = project(smask, mode, grid)
    if not (m.sum() > 0 and (1 - m).sum() > 0):
        return "projected FG or BG mass is zero"
    occ = _windows(m[None], window)[:, 0]
    if not ((1 - occ) > THRESH).any():
        return "empty BG bank"
    return None
