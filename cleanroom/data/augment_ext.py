"""Augmentation extensions for the B12 stream variants (spec §2, `B12a/b`).

`augment.apply` dispatches here when an episode's `aug` carries keys beyond "gamma"/"affine"; default
episodes never reach this module. Gamma is the default one (applied first on its view).

  flip     {"view", "on"}: joint image/mask horizontal flip (last axis) on that view when on (B12a; drawn
           with p=0.5 on the default's chosen affine view, which then has no affine).
  elastic  {"view", "sigma", "alpha", "key"}: added to the default affine of the same view (B12b). Field:
           u ~ U[-1, 1]^(2 x H x W) from SeedSequence(2024, spawn_key=key) (channel 0 = x, 1 = y), each
           channel smoothed by a Gaussian of sigma pixels (scipy.ndimage, constant-zero border), times alpha
           pixels: d = alpha * G_sigma * u. The output pixel p samples the input at A^-1(p + d(p)), i.e. the
           elastic displacement is applied after the affine in the forward sense, composed into one inverse
           sampling grid so the image is interpolated once (bilinear, zero outside; masks nearest,
           background outside). With d = 0 the grid is exactly the default affine grid.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from . import augment

DESIGN_SEED = 2024
KNOWN = ("gamma", "affine", "flip", "elastic")


def elastic_field(key, H, W, sigma, alpha):
    """2 x H x W float32 displacement in pixels (x, y)."""
    rng = np.random.default_rng(np.random.SeedSequence(DESIGN_SEED, spawn_key=tuple(int(k) for k in key)))
    u = rng.uniform(-1.0, 1.0, size=(2, H, W))
    d = np.stack([ndimage.gaussian_filter(u[c], sigma, mode="constant", cval=0.0) for c in range(2)])
    return torch.from_numpy((alpha * d).astype(np.float32))


def warp(img, mask, affine_p, disp=None):
    """Affine (augment._theta convention) composed with an optional displacement field (2 x H x W pixels)."""
    H, W = img.shape
    theta = augment._theta(affine_p, H)
    grid = F.affine_grid(theta, [1, 1, H, W], align_corners=False)
    if disp is not None:
        delta = torch.stack([disp[0] * (2.0 / W), disp[1] * (2.0 / H)], -1)[None]   # normalized, 1 x H x W x 2
        grid = grid + delta @ theta[0, :, :2].t()
    im = F.grid_sample(img[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    mk = F.grid_sample(mask[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
    return im, mk


def apply(views, params):
    unknown = set(params) - set(KNOWN)
    if unknown:
        raise ValueError(f"unknown augmentation keys {sorted(unknown)}")
    aff, flip, el = params.get("affine"), params.get("flip"), params.get("elastic")
    if el is not None and (aff is None or el["view"] != aff["view"]):
        raise ValueError("elastic must be on the affine view")
    if flip is not None and aff is not None and flip["view"] == aff["view"]:
        raise ValueError("flip replaces the affine on its view")
    out = {}
    for v, (img, mask) in views.items():
        img = img.clone()
        mask = mask.clone().float()
        if params["gamma"]["view"] == v:
            img = augment.gamma(img, params["gamma"]["g"])
        if flip is not None and flip["view"] == v and flip["on"]:
            img, mask = img.flip(-1), mask.flip(-1)
        if aff is not None and aff["view"] == v:
            disp = None
            if el is not None:
                disp = elastic_field(el["key"], *img.shape, float(el["sigma"]), float(el["alpha"]))
            img, mask = warp(img, mask, aff, disp)
        out[v] = (img, mask)
    return out
