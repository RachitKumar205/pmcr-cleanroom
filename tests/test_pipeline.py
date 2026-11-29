"""Unit and smoke tests on a synthetic CHAOS-like DICOM tree (no real data)."""
import json
import os

import numpy as np
import pydicom
import pytest
import torch
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from cleanroom.data import augment, manifest as mf
from cleanroom.data.folds import ep2_fold
from cleanroom.data.preprocess import nearest_index, prepare_eval_scan, prepare_training_scan, resize_image, resize_mask
from cleanroom.data.raw import DataError, read_patient
from cleanroom.data.supervoxel3d import body_mask, contiguous_runs, felzenszwalb3d, graph_image, region_map, ssl_pairs
from cleanroom.eval.ep2 import counts, support_slice
from cleanroom.eval.stats import report
from cleanroom.models.alp import BankError, alp_logits, banks, project

CHAOS_IDS = [1, 2, 3, 5, 8, 10, 13, 15, 19, 20, 21, 22, 31, 32, 33, 34, 36, 37, 38, 39]


def _write_plane(path, img, z, spacing=(1.5, 1.5)):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = img.shape
    ds.PixelSpacing = list(spacing)
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0, 0, float(z)]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    ds.PixelData = img.astype(np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def make_patient(root, pid, Z=12, H=64, seed=0, rk_planes=range(3, 6)):
    rng = np.random.default_rng(seed + pid)
    d = os.path.join(root, str(pid), "T2SPIR")
    os.makedirs(os.path.join(d, "DICOM_anon"))
    os.makedirs(os.path.join(d, "Ground"))
    order = rng.permutation(Z)  # file names deliberately not in physical order
    for i in range(Z):
        lab = np.zeros((H, H), np.uint8)
        lab[8:30, 8:40] = 63            # liver
        lab[36:52, 40:56] = 252         # spleen
        lab[36:50, 10:24] = 189         # left kidney
        if i in rk_planes:
            lab[20:30, 44:56] = 126     # right kidney
        img = 100 + 300 * (lab > 0) + 50 * (lab == 252) + rng.normal(0, 5, (H, H))
        air = np.ones((H, H), bool)
        air[4:H - 4, 4:H - 4] = False   # body block; air outside (for the image-only body mask)
        img[air] = np.abs(rng.normal(0, 2, int(air.sum())))
        stem = f"IMG-{pid:04d}-{order[i]:05d}"
        _write_plane(os.path.join(d, "DICOM_anon", stem + ".dcm"), np.clip(img, 0, 4000), z=8.0 * i)
        Image.fromarray(lab).save(os.path.join(d, "Ground", stem + ".png"))


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    for pid in (1, 2, 3, 5, 8, 10):
        make_patient(str(root), pid)
    return str(root)


def test_folds_match_spec_table():
    want = {0: (8, [1, 2, 3, 5]), 1: (19, [8, 10, 13, 15]), 2: (31, [19, 20, 21, 22]),
            3: (36, [31, 32, 33, 34]), 4: (39, [1, 36, 37, 38])}
    for f, (s, q) in want.items():
        fd = ep2_fold(CHAOS_IDS, f)
        assert (fd["support"], fd["queries"], len(fd["train"])) == (s, q, 15)


def test_reader_orders_planes_physically_and_maps_labels(raw):
    sc = read_patient(raw, 1)
    assert np.all(np.diff(sc.z_pos) > 0) and sc.image.shape == (12, 64, 64)
    assert set(np.unique(sc.label).tolist()) == {0, 1, 2, 3, 4}
    assert [i for i in range(12) if (sc.label[i] == 2).any()] == [3, 4, 5]


def test_unknown_label_is_an_error(tmp_path):
    make_patient(str(tmp_path), 7)
    g = os.path.join(tmp_path, "7", "T2SPIR", "Ground")
    f = sorted(os.listdir(g))[0]
    a = np.asarray(Image.open(os.path.join(g, f))).copy()
    a[0, 0] = 77
    Image.fromarray(a).save(os.path.join(g, f))
    with pytest.raises(DataError):
        read_patient(str(tmp_path), 7)


def test_resampling_conventions():
    assert nearest_index(2, 1).tolist() == [1]                  # exact tie -> higher source index
    assert nearest_index(4, 8).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    c = np.full((1, 10, 13), 3.0, np.float32)
    assert np.allclose(resize_image(c), 3.0)
    m = np.zeros((1, 8, 8), np.uint8)
    m[0, :4] = 1
    assert resize_mask(m, 16)[0, :8].all() and not resize_mask(m, 16)[0, 8:].any()


def test_setting2_excludes_heldout_planes_and_normalizes_on_eligible(raw):
    p = prepare_training_scan(read_patient(raw, 1), heldout=2)
    assert p["eligible"].tolist() == [i not in (3, 4, 5) for i in range(12)]
    e = p["image"][p["eligible"]]
    assert abs(float(e.mean())) < 1e-4 and abs(float(e.std()) - 1) < 1e-3


def test_felzenszwalb_two_blocks_and_runs():
    vol = np.zeros((3, 8, 8), np.float32)
    vol[:, :, 4:] = 5.0
    lab = felzenszwalb3d(vol, [1.0, 1.0], 1.0, 1.0, min_size=10)
    assert len(np.unique(lab)) == 2 and (lab[:, :, :4] == lab[0, 0, 0]).all()
    assert contiguous_runs([True, True, False, True]) == [(0, 2), (3, 4)]


def test_region_map_respects_gaps(raw):
    p = prepare_training_scan(read_patient(raw, 2), heldout=2)
    regions, runs, info = region_map(p, min_size=500)
    assert runs == [(0, 3), (6, 12)] and (regions[3:6] == -1).all()
    e = np.concatenate([regions[0:3], regions[6:12]])
    assert (e[:, :8, :] == 0).all() and (e[:, 24:232, 24:232] > 0).all()   # air masked to 0, body positive
    assert not (set(np.unique(regions[0:3])) & set(np.unique(regions[6:12]))) - {0}  # no region spans the gap (0 = outside body)
    pairs = ssl_pairs(regions, runs)
    assert pairs and all(z + 1 < 12 and not (3 <= z <= 5 or 3 <= z + 1 <= 5) for v in pairs.values() for z in v)


def test_alp_banks_and_errors():
    m = torch.zeros(256, 256)
    m[64:192, 64:192] = 1
    occ = project(m)
    assert occ.shape == (32, 32) and float(occ.sum()) == 16 * 16
    feat = torch.randn(256, 32, 32)
    fg, bg = banks(feat, occ, 4)
    assert fg.shape[0] == 16 + 1 and bg.shape[0] == 48      # 16 full FG windows + global; 48 BG windows
    with pytest.raises(BankError):
        banks(feat, torch.ones(32, 32), 4)
    lg = alp_logits(torch.randn(256, 32, 32), feat, m, 4)
    assert lg.shape == (2, 256, 256)


def test_identity_affine_and_gamma():
    img = torch.rand(256, 256)
    mask = (img > 0.5).float()
    p = {"zoom": 1.0, "rot_deg": 0.0, "tx": 0.0, "ty": 0.0}
    im, mk = augment.affine(img, mask, p)
    assert torch.allclose(im, img, atol=1e-4) and torch.equal(mk, mask)  # grid float error ~1e-5
    g = augment.gamma(img, 1.0)
    assert torch.allclose(g, img, atol=1e-6)


def _fold_inputs(raw, pids):
    preps, regions, pools = {}, {}, {}
    for pid in pids:
        preps[pid] = prepare_training_scan(read_patient(raw, pid), heldout=2)
        regions[pid], runs, _ = region_map(preps[pid], min_size=500)
        pools[pid] = ssl_pairs(regions[pid], runs, min_pixels=50)
    return preps, regions, pools


def test_manifest_is_deterministic_and_valid(raw):
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    (e1, r1), (e2, _) = mf.build(0, preps, pools, regions, 200), mf.build(0, preps, pools, regions, 200)
    assert mf.digest(e1) == mf.digest(e2) and mf.digest(e1) != mf.digest(mf.build(1, preps, pools, regions, 200)[0])
    assert 60 < sum(e["type"] == "ssl" for e in e1) < 140
    for e in e1:
        if e["type"] == "labeled":
            assert e["support"]["pid"] != e["query"]["pid"] and e["target"] in (1, 3, 4)
            assert preps[e["support"]["pid"]]["eligible"][e["support"]["plane"]]
        else:
            assert e["support"]["pid"] == e["query"]["pid"] and abs(e["support"]["plane"] - e["query"]["plane"]) == 1
    assert mf.validate(e1, preps, regions) == []
    assert all(mf.ssl_admissible(e, preps, regions) is None for e in e1 if e["type"] == "ssl")


def test_graph_image_and_body_mask():
    img = np.random.default_rng(0).normal(size=(3, 8, 8))
    g, (lo, hi) = graph_image(img, np.array([True, True, False]))
    assert np.isclose(g[:2].min(), 0) and np.isclose(g[:2].max(), 255) and lo == img[:2].min()
    with pytest.raises(ValueError):
        graph_image(np.ones((2, 4, 4)), np.array([True, True]))
    p = np.zeros((10, 10))
    p[1:4, 1:4] = 50        # 9 px, first in raster order
    p[6:9, 6:9] = 50        # 9 px tie -> first component wins
    assert body_mask(p).sum() == 9 and body_mask(p)[2, 2]
    ring = np.zeros((10, 10))
    ring[2:8, 2:8] = 50
    ring[4:6, 4:6] = 0      # enclosed hole is filled
    assert body_mask(ring)[4:6, 4:6].all() and body_mask(ring).sum() == 36
    assert not body_mask(np.zeros((5, 5))).any()


def test_ssl_admissibility_rejects_and_conditions(raw):
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 120)
    # labeled episodes and episode types do not depend on the SSL pool or its rejections
    small = {pid: (v if pid != 3 else {}) for pid, v in pools.items()}
    eps2, _ = mf.build(0, preps, small, regions, 120)
    assert [e["type"] for e in eps] == [e["type"] for e in eps2]
    assert [e for e in eps if e["type"] == "labeled"] == [e for e in eps2 if e["type"] == "labeled"]
    # a region filling the whole plane has no local BG window: every proposal fails, build stops at 64
    full = {pid: np.where(r >= 0, 1, r).astype(np.int32) for pid, r in regions.items()}
    fpools = {pid: {1: [z for z in range(r.shape[0] - 1) if (r[z] >= 0).all() and (r[z + 1] >= 0).all()]}
              for pid, r in full.items()}
    ep = mf._ssl_proposal(0, 0, 0, fpools, sorted(fpools))
    assert mf.ssl_admissible(ep, preps, full).startswith("support before warp")
    with pytest.raises(mf.AdmissibilityError):
        mf.build(0, preps, fpools, full, 50)
    # a sliver at the border that leaves the field of view after the warp is rejected after the warp
    sliver = {pid: np.where(r >= 0, 0, r).astype(np.int32) for pid, r in regions.items()}
    for r in sliver.values():
        r[r[:, 0, 0] >= 0, :, 250:] = 7
    ep = {"id": 0, "type": "ssl", "region": 7, "support": {"pid": 1, "plane": 0}, "query": {"pid": 1, "plane": 1},
          "aug": {"gamma": {"view": "query", "g": 1.0},
                  "affine": {"view": "query", "zoom": 1.2, "rot_deg": 0.0, "tx": 0.0, "ty": 0.0}}}
    assert mf.ssl_admissible(ep, preps, sliver) == "query mask empty after warp"


def test_ep2_support_slice_and_counts():
    lab = np.zeros((6, 4, 4), np.uint8)
    lab[1:5, 0, 0] = 2
    assert support_slice(lab, 2) == 3                          # 4 positive slices -> later middle
    pred, gt = np.zeros((2, 2), bool), np.zeros((2, 2), bool)
    assert counts(pred, gt)["dice"] == 1.0                      # both empty
    pred[0, 0] = gt[0, 0] = gt[1, 1] = True
    assert counts(pred, gt) == {"tp": 1, "fp": 0, "fn": 1, "dice": 2 / 3}


def test_paired_report_groups_patients():
    def row(f, q, o, d):
        return {"fold": f, "query": q, "organ": o, "seen": o != 2, "support_slice": 0, "dice": d, "tp": 1, "fp": 0, "fn": 0}
    ctrl = [row(0, 1, 2, .5), row(4, 1, 2, .5), row(0, 2, 2, .5)]
    cand = [row(0, 1, 2, .6), row(4, 1, 2, .8), row(0, 2, 2, .4)]
    rep = report(cand, ctrl)["unseen"]
    assert rep["n_patients"] == 2 and rep["n_rows"] == 3      # patient 1 repeats across folds
    assert abs(rep["mean_delta"] - ((20 + (-10)) / 2)) < 1e-9   # average within patient, then patients


def test_encoder_shape_cpu():
    from cleanroom.models.encoder import Encoder
    enc = Encoder(coco=False).eval()
    with torch.no_grad():
        assert enc(torch.randn(1, 3, 256, 256)).shape == (1, 256, 32, 32)


def test_train_fork_and_b01_update(raw, tmp_path, monkeypatch):
    from cleanroom.train import loop
    monkeypatch.setattr(loop, "BASE_UPDATES", 2)
    monkeypatch.setattr(loop, "CONT_UPDATES", 2)
    monkeypatch.setattr(loop, "CALIB_EPISODES", 2)
    monkeypatch.setattr(loop, "CKPT_EVERY", 1)
    monkeypatch.setattr(loop, "Encoder", lambda coco=True: __import__("cleanroom.models.encoder", fromlist=["Encoder"]).Encoder(coco=False))
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3])
    eps, _ = mf.build(0, preps, pools, regions, 4)
    t = loop.Trainer(0, preps, regions, eps, str(tmp_path), torch.device("cpu"), {"fold": 0})
    t.run_base(log_every=0)
    base = os.path.join(tmp_path, "base", "step00002.pth")
    _, last = t.run_arm("B01", base, log_every=0)
    cal = json.load(open(os.path.join(tmp_path, "B01_match25.json")))
    assert cal["active"] and len(cal["norms"]) == 2 and cal["floor"] > 0
    assert last["lam"] > 0 and last["step"] == 4
    rows = [json.loads(x) for x in open(os.path.join(tmp_path, "B01_journal.jsonl"))]
    assert [r["step"] for r in rows] == [3, 4] and abs(rows[0]["lr"] - 1e-3) < 1e-12
    ck = torch.load(os.path.join(tmp_path, "B01", "step00004.pth"), weights_only=False)
    assert ck["head"] is None and 0 in ck["extra"]["match25"]
    # resume from the 3-step arm checkpoint reproduces the same final journal row
    os.remove(os.path.join(tmp_path, "B01_journal.jsonl"))
    _, again = t.run_arm("B01", base, resume=os.path.join(tmp_path, "B01", "step00003.pth"), log_every=0)
    assert again["step"] == 4 and abs(again["loss_base"] - last["loss_base"]) < 1e-6


def test_eval_scan_uses_all_planes(raw):
    q = prepare_eval_scan(read_patient(raw, 3))
    assert abs(float(q["image"].mean())) < 1e-4 and q["native_shape"] == (64, 64)
