"""Raw CHAOS MR T2SPIR reader (spec §1, "Data, folds and eligibility").

Layout: <root>/<patient>/T2SPIR/DICOM_anon/*.dcm with label PNGs of matching stems in
<root>/<patient>/T2SPIR/Ground/. Planes are ordered by physical position along the slice normal
(never by file name), geometry is validated, and raw label values map to
0/63/126/189/252 -> background/liver/right kidney/left kidney/spleen (0..4). Any other label
value is an error.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pydicom
from PIL import Image

LABEL_MAP = {0: 0, 63: 1, 126: 2, 189: 3, 252: 4}
ORGANS = {1: "liver", 2: "right_kidney", 3: "left_kidney", 4: "spleen"}


class DataError(RuntimeError):
    """A raw-data contract violation (never silently repaired)."""


@dataclass
class Scan:
    pid: int
    image: np.ndarray          # Z x H x W float32, DICOM rescale applied, physical order
    label: np.ndarray          # Z x H x W uint8 in 0..4
    spacing_yx: tuple          # native in-plane (row, column) spacing in mm
    z_pos: np.ndarray          # Z positions along the slice normal (mm), strictly increasing
    stems: list                # source file stem per plane
    affine: np.ndarray         # 4x4 voxel(z,y,x) -> patient mm
    meta: dict = field(default_factory=dict)


def map_labels(png, where=""):
    vals = np.unique(png)
    bad = [int(v) for v in vals if int(v) not in LABEL_MAP]
    if bad:
        raise DataError(f"unknown label values {bad} in {where}")
    lut = np.zeros(256, dtype=np.uint8)
    for k, v in LABEL_MAP.items():
        lut[k] = v
    return lut[png]


def _normal(ds):
    o = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
    n = np.cross(o[:3], o[3:])
    return o, n / np.linalg.norm(n)


def read_patient(root, pid):
    pdir = os.path.join(root, str(pid), "T2SPIR")
    ddir, gdir = os.path.join(pdir, "DICOM_anon"), os.path.join(pdir, "Ground")
    if not (os.path.isdir(ddir) and os.path.isdir(gdir)):
        raise DataError(f"patient {pid}: missing {ddir} or {gdir}")
    dcm = {os.path.splitext(f)[0]: f for f in os.listdir(ddir) if f.lower().endswith(".dcm")}
    png = {os.path.splitext(f)[0]: f for f in os.listdir(gdir) if f.lower().endswith(".png")}
    if set(dcm) != set(png):
        raise DataError(f"patient {pid}: DICOM/label stems differ: only DICOM {sorted(set(dcm) - set(png))[:5]}, "
                        f"only label {sorted(set(png) - set(dcm))[:5]}")
    if not dcm:
        raise DataError(f"patient {pid}: no DICOM planes")
    planes = []
    ref = None
    for stem in dcm:
        ds = pydicom.dcmread(os.path.join(ddir, dcm[stem]))
        o, n = _normal(ds)
        if ref is None:
            ref = (o, n, (int(ds.Rows), int(ds.Columns)), tuple(float(v) for v in ds.PixelSpacing))
        elif not (np.allclose(o, ref[0], atol=1e-4) and (int(ds.Rows), int(ds.Columns)) == ref[2]
                  and np.allclose([float(v) for v in ds.PixelSpacing], ref[3], atol=1e-5)):
            raise DataError(f"patient {pid}: inconsistent orientation/shape/spacing at {stem}")
        pos = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
        img = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0)) \
            + float(getattr(ds, "RescaleIntercept", 0.0))
        lab = np.asarray(Image.open(os.path.join(gdir, png[stem])))
        if lab.ndim != 2 or lab.shape != img.shape:
            raise DataError(f"patient {pid}: label {stem} shape {lab.shape} != image {img.shape}")
        planes.append((float(pos @ n), stem, img, map_labels(lab, f"{pid}/{stem}"), pos))
    planes.sort(key=lambda p: p[0])
    z = np.array([p[0] for p in planes])
    if len(z) > 1 and not np.all(np.diff(z) > 1e-3):
        raise DataError(f"patient {pid}: planes not strictly ordered along the normal (duplicates?)")
    assert ref is not None
    o, n, _, (sy, sx) = ref
    aff = np.eye(4)
    aff[:3, 0] = n * (np.diff(z).mean() if len(z) > 1 else 1.0)
    aff[:3, 1] = o[3:] * sy   # rows advance along the column direction cosine
    aff[:3, 2] = o[:3] * sx
    aff[:3, 3] = planes[0][4]
    return Scan(pid=int(pid), image=np.stack([p[2] for p in planes]), label=np.stack([p[3] for p in planes]),
                spacing_yx=(sy, sx), z_pos=z, stems=[p[1] for p in planes], affine=aff)


def list_patients(root):
    ids = sorted(int(d) for d in os.listdir(root) if d.isdigit() and os.path.isdir(os.path.join(root, d, "T2SPIR")))
    if not ids:
        raise DataError(f"no CHAOS MR patients under {root}")
    return ids
