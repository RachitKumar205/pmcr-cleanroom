"""Report: pairwise comparisons, the CRR x Dice interaction and the failure ledger on synthetic rows."""
import json
import os
import subprocess
import sys

import numpy as np


def _write(runs, arm, fold, dice, readout=False):
    d = os.path.join(runs, f"fold{fold}", "readouts", arm) if readout else os.path.join(runs, f"fold{fold}", arm, "ep2")
    os.makedirs(d, exist_ok=True)
    rows = [{"fold": fold, "query": q + 10 * fold % 7, "organ": o, "seen": o != 2, "support_slice": 3,
             "dice": float(dice[(qi * 4 + oi) % len(dice)]), "tp": 1, "fp": 0, "fn": 0}
            for qi, q in enumerate((1, 2, 3, 5)) for oi, o in enumerate((1, 2, 3, 4))]
    json.dump({"rows": rows}, open(os.path.join(d, "rows.json"), "w"))


def test_report_pairs_interaction_and_ledger(tmp_path):
    runs, logs = str(tmp_path / "runs"), str(tmp_path / "logs")
    os.makedirs(logs)
    rng = np.random.default_rng(0)
    base = rng.uniform(.3, .8, 16)
    for f in range(5):
        _write(runs, "B00", f, base)
        _write(runs, "B07", f, base + .01)
        _write(runs, "C03", f, base + .02)
        _write(runs, "C04", f, base + .05)          # interaction = .05 - .01 - .02 = +2 points
        _write(runs, "G10", f, base - .01, readout=True)
    open(os.path.join(logs, "clean-q-P02-f0.log"), "w").write(
        "2026 stderr F cleanroom.models.pcm.SinkhornError: Sinkhorn failed: residual 0.0004\n")
    out = str(tmp_path / "REPORT.md")
    subprocess.run([sys.executable, "scripts/report.py", "--runs", runs, "--logs", logs, "--out", out],
                   check=True, capture_output=True)
    res = json.load(open(out[:-3] + ".json"))
    assert abs(res["pairs"]["B07 - B00"]["seen"]["mean_delta"] - 1.0) < 1e-6
    assert abs(res["pairs"]["G10 - B00"]["unseen"]["mean_delta"] + 1.0) < 1e-6
    crr = res["interactions"]["CRR x Dice (C04 - B07 - C03 + B00)"]
    assert abs(crr["seen"]["mean_delta"] - 2.0) < 1e-6 and crr["folds"] == [0, 1, 2, 3, 4]
    assert "SinkhornError" in res["ledger"]["P02"]["0"] and "P02" not in res["not_finished"]
    assert "B01" in res["not_finished"]
