"""Frozen-parameter augmentation (spec §1, "Augmentation").

Per episode, gamma and affine are each applied to one view chosen by a fair coin (gamma first when both
fall on the same view). Gamma: a + (b-a)((x-a)/(b-a))^g for a non-constant image, g ~ U[0.5, 1.5].
Affine: centred isotropic zoom U[0.9, 1.2], rotation U[-5, 5] degrees, then translations U[-5, 5] image
pixels; inverse sampling, bilinear for images (zero outside, in standardized units) and nearest for masks
(background outside). Same geometry for image and mask; gamma never touches masks. No other transforms.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


def draw_params(rng):
    return {"gamma": {"view": "support" if rng.random() < 0.5 else "query", "g": float(rng.uniform(0.5, 1.5))},
            "affine": {"view": "support" if rng.random() < 0.5 else "query", "zoom": float(rng.uniform(0.9, 1.2)),
                       "rot_deg": float(rng.uniform(-5, 5)), "tx": float(rng.uniform(-5, 5)),
                       "ty": float(rng.uniform(-5, 5))}}


def gamma(img, g):
    a, b = float(img.min()), float(img.max())
    if b <= a:
        return img
    return a + (b - a) * ((img - a) / (b - a)) ** g


def _theta(p, size):
    """affine_grid matrix mapping output normalized coords to input coords (inverse of the forward map)."""
    c, s = math.cos(math.radians(p["rot_deg"])), math.sin(math.radians(p["rot_deg"]))
    fwd = p["zoom"] * np.array([[c, -s], [s, c]])
    inv = np.linalg.inv(fwd)
    t = np.array([2.0 * p["tx"] / size, 2.0 * p["ty"] / size])
    th = np.zeros((2, 3))
    th[:, :2] = inv
    th[:, 2] = -inv @ t
    return torch.tensor(th, dtype=torch.float32)[None]


def affine(img, mask, p):
    """img: H x W float tensor, mask: H x W {0,1} tensor."""
    H, W = img.shape
    grid = F.affine_grid(_theta(p, H), [1, 1, H, W], align_corners=False)
    im = F.grid_sample(img[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    mk = F.grid_sample(mask[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
    return im, mk


def apply(views, params):
    """views: {"support": (img, mask), "query": (img, mask)} as tensors; returns the same structure.
    Parameters with keys beyond gamma/affine (stream variants, e.g. B12 flip/elastic) are handled by
    augment_ext; default episodes take the unchanged path below."""
    if set(params) - {"gamma", "affine"}:
        from . import augment_ext
        return augment_ext.apply(views, params)
    out = {}
    for v, (img, mask) in views.items():
        img = img.clone()
        mask = mask.clone().float()
        if params["gamma"]["view"] == v:
            img = gamma(img, params["gamma"]["g"])
        if params["affine"]["view"] == v:
            img, mask = affine(img, mask, params["affine"])
        out[v] = (img, mask)
    return out
