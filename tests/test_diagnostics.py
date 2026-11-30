"""Frozen non-EP2 diagnostics (scripts/diagnostics.py): PM12, PM02-scoring, PM03-support_only and G11 run on
synthetic development episodes from fake 15k parent checkpoints, write finite values, label the exposure and
leave the model state unchanged."""
import json
import math
import os
import sys

import pytest
import torch

from cleanroom import arms
from cleanroom.data import manifest as mf
from cleanroom.models.encoder import Encoder
from cleanroom.train import loop
from test_pipeline import _fold_inputs, raw  # noqa: F401  (module fixture)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import diagnostics as dg  # noqa: E402

N_DEV = 8
BASE, CONT = 2, 2


@pytest.fixture(scope="module")
def setup(raw, tmp_path_factory):  # noqa: F811
    mp = pytest.MonkeyPatch()
    mp.setattr(loop, "BASE_UPDATES", BASE)
    mp.setattr(loop, "CONT_UPDATES", CONT)
    runs = str(tmp_path_factory.mktemp("runs"))
    preps, regions, pools = _fold_inputs(raw, [1, 2, 3, 5])
    eps, _ = mf.build(0, preps, pools, regions, BASE + N_DEV)
    t = loop.Trainer(0, preps, regions, eps, os.path.join(runs, "fold0"), torch.device("cpu"), {"fold": 0})
    torch.manual_seed(0)
    enc_state = Encoder(coco=False).state_dict()
    for parent in ("P02", "P02-s500", "PM02-K16", "B00"):
        rec = arms.resolve(parent)
        model = t.build_arm_model(rec, enc_state)
        path = dg.ckpt_path(runs, 0, parent)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model": model.encoder.state_dict(), "head": None,
                    "aux_modules": model.aux_modules.state_dict() if len(model.aux_modules) else None,
                    "step": BASE + CONT, "arm": parent, "arm_digest": arms.digest(rec), "binding": {"fold": 0},
                    "extra": {}}, path)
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


@pytest.mark.parametrize("arm_id", ["PM12", "PM12-s500", "PM02-scoring", "PM03-support_only", "G11"])
def test_diagnostic_runs_finite_and_frozen(setup, arm_id):
    t, runs, eps = setup
    rng = torch.get_rng_state()
    out, path = dg.run(t, arm_id, runs, N_DEV)
    assert torch.equal(rng, torch.get_rng_state())
    assert path == os.path.join(runs, "fold0", "readouts", arm_id, "diagnostic.json")
    disk = json.load(open(path))
    assert disk["exposure"] == "training-lineage, exposed" and disk["state_unchanged"]
    assert disk["development_episodes"]["first_id"] == BASE and disk["development_episodes"]["n"] == N_DEV
    assert disk["step"] == BASE + CONT and disk["parent_digest_match"] and disk["definition"]
    assert disk["arm_digest"] == arms.digest(arms.resolve(arm_id))
    if arm_id == "PM12":      # 50-sweep parent: Sinkhorn gate failures are recorded per episode, never skipped
        assert disk["n_records"] + len(disk["failures"]) == N_DEV
        assert all(f["error"].startswith("SinkhornError") for f in disk["failures"])
        if not disk["n_records"]:
            return
    assert disk["n_records"] > 0, disk["failures"]
    assert all(math.isfinite(v) for v in _numbers(disk["episodes"]))
    assert all(math.isfinite(v) for v in _numbers(disk["summary"]))
    v = disk["episodes"][0]["values"]
    if arm_id.startswith("PM12"):
        assert set(v["scores"]) == {"true", "shift1", "shift_mean", "flat"}
        assert disk["n_records"] + len(disk["failures"]) == N_DEV
    elif arm_id == "PM02-scoring":
        assert set(v["by_K"]) == {"K8", "K16", "K32"} and disk["strata_rule"]
        for K, c in v["by_K"].items():
            assert c["k"] <= int(K[1:]) and 0 < c["retained_energy"] <= 1 + 1e-6
            assert c["err_full"] < 1e-3 and c["err_truncated"] <= c["err_support_only"] + 1e-5
        assert "strata" in disk["summary"]
    elif arm_id == "PM03-support_only":
        assert set(v["scoring"]) == {"raw", "truncated", "support_only"}
        assert v["err_truncated"] <= v["err_support_only"] + 1e-5
    else:
        s, two = v["single"], v["two_donor"]
        assert (s["n_fg_anchors"], s["n_bg_anchors"]) == (two["n_fg_anchors"], two["n_bg_anchors"])
        r = disk["episodes"][0]
        assert r["donor2"]["pid"] not in (r["donor1"]["pid"], r["query"]["pid"])
        assert "mode_stratum" in disk["summary"]


def test_mutation_is_an_error(setup, monkeypatch):
    t, runs, _ = setup
    real = dg.pm03_episode

    def bad(params, e):
        t._model_hook.encoder.proj.weight.add_(1.0)
        return real(params, e)

    real_load = dg.load_frozen

    def load(tt, rec, r):
        out = real_load(tt, rec, r)
        t._model_hook = out[0]
        return out

    monkeypatch.setattr(dg, "load_frozen", load)
    monkeypatch.setattr(dg, "pm03_episode", bad)
    with pytest.raises(RuntimeError, match="mutated"):
        dg.run(t, "PM03-support_only", runs, 2)


def test_helpers():
    assert dg.auc([2.0, 3.0], [1.0]) == 1.0 and dg.auc([1.0], [1.0]) == 0.5 and dg.auc([], [1.0]) is None
    g = torch.zeros(4, 4, dtype=torch.bool)
    g[0, :] = True
    g[3, :] = True
    assert dg.n_components(g.numpy()) == 2 and dg.n_components((~g).numpy()) == 1
    assert dg.kind_of("PM12-s500") == "pm12" and dg.kind_of("PM02-scoring-s500") == "pm02"
    assert dg.kind_of("G11") == "g11" and dg.kind_of("P02") is None
    for a in ("PM12-s500", "PM02-scoring-s500", "PM03-support_only-s500"):
        rec = arms.resolve(a)
        assert rec["kind"] == "frozen" and rec["parent"].endswith("-s500")
