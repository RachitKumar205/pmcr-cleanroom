"""G11f frozen support-composition diagnostic (spec/g11f-definition.md): count rules, fill, and a full run on the
tiny pipeline fixture with the eval/fit blocks shrunk."""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

from cleanroom import arms
from cleanroom.data import manifest as mf
from cleanroom.models.encoder import Encoder
from cleanroom.train import loop
from test_pipeline import _fold_inputs, raw  # noqa: F401  (module fixture)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import diagnostics as dg  # noqa: E402

BASE, CONT, EVAL_N, FIT_N = 2, 2, 24, 40


def test_count_rules():
    assert dg.g11f_flatten_counts([5, 0, 2, 1], 8) == [3, 0, 3, 2]
    assert dg.g11f_drop_counts([5, 0, 2, 1], "dominant") == ([0, 0, 5, 3], 0)
    assert dg.g11f_drop_counts([5, 0, 2, 1], "minor") == ([6, 0, 2, 0], 3)
    assert dg.g11f_drop_counts([3, 3, 1, 1], "dominant") == ([0, 5, 2, 1], 0)    # ties -> lowest index
    for a in ([5, 0, 2, 1], [1, 1, 1, 1], [9, 4, 0, 0], [2, 7, 3, 1]):
        n = sum(a)
        assert sum(dg.g11f_flatten_counts(a, n)) == n
        for w in ("dominant", "minor"):
            t, r = dg.g11f_drop_counts(a, w)
            assert sum(t) == n and t[r] == 0 and all(t[m] >= a[m] for m in range(4) if m != r)


def test_fill_is_exact_and_seeded():
    m = np.array([0, 0, 0, 0, 0, 2, 2, 3])
    for t in ([3, 0, 3, 2], [0, 0, 5, 3], [6, 0, 2, 0]):
        i1 = dg.g11f_fill(m, t, np.random.default_rng(1))
        i2 = dg.g11f_fill(m, t, np.random.default_rng(1))
        assert np.array_equal(i1, i2) and np.bincount(m[i1], minlength=4).tolist() == t
        for k in range(4):           # each identity appears floor or ceil(t/a) times
            own = np.nonzero(m == k)[0]
            if t[k]:
                c = np.array([np.sum(i1 == j) for j in own])
                assert c.min() >= t[k] // len(own) and c.max() <= -(-t[k] // len(own))


@pytest.fixture(scope="module")
def setup(raw, tmp_path_factory):  # noqa: F811
    mp = pytest.MonkeyPatch()
    mp.setattr(loop, "BASE_UPDATES", BASE)
    mp.setattr(loop, "CONT_UPDATES", CONT)
    mp.setattr(dg, "G11F_EVAL_N", EVAL_N)
    mp.setattr(dg, "G11F_FIT_N", FIT_N)
    runs = str(tmp_path_factory.mktemp("runs"))
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3, 5])
    eps, _ = mf.build(0, preps, pools, regions, BASE + EVAL_N + FIT_N)
    t = loop.Trainer(0, preps, regions, eps, os.path.join(runs, "fold0"), torch.device("cpu"), {"fold": 0})
    torch.manual_seed(0)
    rec = arms.resolve("B00")
    model = t.build_arm_model(rec, Encoder(coco=False).state_dict())
    path = dg.ckpt_path(runs, 0, "B00")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.encoder.state_dict(), "head": None, "aux_modules": None, "step": BASE + CONT,
                "arm": "B00", "arm_digest": arms.digest(rec), "binding": {"fold": 0}, "extra": {}}, path)
    yield t, runs, eps
    mp.undo()


def _numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _numbers(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _numbers(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield x


def test_g11f_run(setup):
    t, runs, eps = setup
    rng = torch.get_rng_state()
    out, path = dg.run(t, "G11f", runs, 999)            # CLI episode count is ignored for G11f
    assert torch.equal(rng, torch.get_rng_state())
    disk = json.load(open(path))
    assert disk["state_unchanged"] and disk["development_episodes"]["n"] == EVAL_N + FIT_N
    assert disk["modes"]["eval_block"] == [BASE, BASE + EVAL_N - 1]
    assert disk["modes"]["fit_block"] == [BASE + EVAL_N, BASE + EVAL_N + FIT_N - 1]
    assert disk["n_records"] > 0, disk["failures"]
    assert all(math.isfinite(v) for v in _numbers(disk["episodes"]))
    lab_eval = [e for e in eps if e["type"] == "labeled" and BASE <= e["id"] < BASE + EVAL_N]
    assert disk["n_records"] + len(disk["failures"]) == len(lab_eval)
    for r in disk["episodes"]:
        c = r["values"]["conditions"]
        assert set(c) == set(dg.G11F_CONDITIONS)
        ctrl = c["control"]["scores"]
        for name, v in c.items():
            if v["status"] != "ok":
                assert v["status"] in ("not_applicable", "no_second_donor")
                continue
            s = v["scores"]
            assert (s["fg_anchors"], s["bg_anchors"]) == (ctrl["fg_anchors"], ctrl["bg_anchors"])
            if name.endswith(("flatten", "dominant", "minor")):
                cls = name[:2]
                assert sum(v["mode_counts"]) == ctrl[f"{cls}_anchors"]
                assert s[f"{cls}_identities"] <= ctrl[f"{cls}_identities"]
                if "drop" in name:
                    assert v["mode_counts"][v["removed_mode"]] == 0
        if c["two_donor"]["status"] == "ok":
            assert r["donor2"]["pid"] not in (r["donor1"]["pid"], r["query"]["pid"])
            for cls in ("fg", "bg"):
                al = c["two_donor"]["allocation"][cls]
                assert al["donor1"] + al["donor2"] == ctrl[f"{cls}_anchors"]
    assert set(disk["summary"]["all"]) == set(dg.G11F_CONDITIONS[1:])
    ok = {n: sum(r["values"]["conditions"][n]["status"] == "ok" for r in disk["episodes"]) for n in dg.G11F_CONDITIONS}
    assert all(ok[n] > 0 for n in dg.G11F_CONDITIONS), ok           # every condition actually exercised
