import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import readback  # noqa: E402


def _rec(step, **kw):
    return {"step": step, "episode": step - 1, "type": "labeled", "gn_unclipped": 1.0, "gn_clipped": 1.0, **kw}


def test_journal_receipt_counts_resume_repeats_and_sham(tmp_path):
    eps = [{"type": "labeled"}] * 15000
    lines = [_rec(s, aux=[{"name": "pcm", "lam": .05, "active": True}], pcm_loss=.1, pcm_k=4,
                  pcm_plan_residual=1e-6, pcm_plan_sweeps=500, pcm_informative=int(s % 2 == 0),
                  pcm_ref_diff=float(s % 2 == 0)) for s in range(10001, 15001)]
    lines.insert(1000, _rec(10500))                         # a resumed job re-runs a step
    p = tmp_path / "j.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in lines) + '{"step": 150')   # truncated last line
    r = readback.journal_receipt(str(p), eps)
    assert r["executed"] == 5000 and r["missing"] == 0
    assert r["repeated_lines"] == 1 and r["unparsable_lines"] == 1
    assert r["episode_mismatch"] == 0 and r["type_mismatch"] == 0
    assert r["aux"][0]["active_frac"] == 1.0 and r["aux"][0]["lam"]["median"] == .05
    assert abs(r["pcm"]["ref_changed_frac"] - .5) < 1e-3
    assert r["pcm"]["plan_sweeps"] == [500]


def test_sources_counts_b09_alias_once():
    ep = {"support": {"pid": 37, "plane": 2}, "query": {"pid": "fz2d:37", "plane": 2}}
    s = readback.sources([ep] * 15000)
    assert s["distinct_planes"] == 1 and s["distinct_pairs"] == 1
