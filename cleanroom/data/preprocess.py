"""In-plane resampling, Setting-2 eligibility and scan normalization (spec §1).

* Whole field of view resized independently to 256x256 per plane: half-pixel bilinear for images with
  border replication; nearest for masks on the same pixel centres, ties to the higher source index.
* No through-plane interpolation, no crop.
* Training scans keep the resized pre-z-score image ("resized") only as SSL graph input.
* Training scans: z-score from all *eligible* resized planes (population mean/SD).
  Evaluation scans: z-score from all planes of that scan alone.
* The inverse map (256 -> native grid) used for scoring is the same half-pixel bilinear convention.
"""
import numpy as np
import torch
import torch.nn.functional as F

SIZE = 256


def resize_image(img, size=SIZE):
    """Z x H x W float -> Z x size x size, half-pixel bilinear, border replication."""
    t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()


def nearest_index(n_in, n_out):
    """Source index for each output pixel centre: src = (i + 0.5) * n_in / n_out - 0.5, rounded to the
    nearest source pixel with exact ties going to the higher index."""
    src = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
    idx = np.floor(src + 0.5).astype(np.int64)
    return np.clip(idx, 0, n_in - 1)


def resize_mask(lab, size=SIZE):
    """Z x H x W integer labels -> Z x size x size by nearest neighbour on the same pixel centres."""
    iy, ix = nearest_index(lab.shape[1], size), nearest_index(lab.shape[2], size)
    return lab[:, iy][:, :, ix]


def reproject_margin(margin, shape):
    """256x256 continuous FG-BG margin -> native H x W with the bound half-pixel bilinear map."""
    t = torch.as_tensor(margin, dtype=torch.float32)[None, None]
    return F.interpolate(t, size=tuple(shape), mode="bilinear", align_corners=False)[0, 0]


def setting2_eligible(label, heldout):
    """Planes with no voxel of the held-out organ (Setting 2): only these may supply training inputs."""
    return ~(label == heldout).reshape(label.shape[0], -1).any(1)


def zscore(img, planes=None):
    """Population z-score from the given planes (all if None). Zero or non-finite SD is an error."""
    ref = img if planes is None else img[planes]
    mu, sd = float(ref.mean(dtype=np.float64)), float(ref.std(dtype=np.float64))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError(f"degenerate scan statistics (mean {mu}, sd {sd})")
    return ((img - mu) / sd).astype(np.float32), (mu, sd)


def prepare_training_scan(scan, heldout):
    """Resized image/label plus Setting-2 eligibility; normalization from eligible planes only."""
    resized, lab = resize_image(scan.image), resize_mask(scan.label)
    elig = setting2_eligible(scan.label, heldout)  # native labels decide (spec: before any resampling)
    if not elig.any():
        raise ValueError(f"patient {scan.pid}: no Setting-2 eligible plane")
    img, stats = zscore(resized, elig)
    sy, sx = scan.spacing_yx
    eff = (sy * scan.image.shape[1] / SIZE, sx * scan.image.shape[2] / SIZE)
    return {"pid": scan.pid, "image": img, "resized": resized, "label": lab, "eligible": elig, "stats": stats,
            "spacing_eff": eff, "z_pos": scan.z_pos, "stems": scan.stems}


def prepare_eval_scan(scan):
    img, stats = zscore(resize_image(scan.image))
    return {"pid": scan.pid, "image": img, "label_native": scan.label, "label": resize_mask(scan.label),
            "stats": stats, "native_shape": scan.image.shape[1:], "z_pos": scan.z_pos, "stems": scan.stems}
