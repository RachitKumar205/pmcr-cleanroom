"""Stage-1 results report: every finished arm against its declared matched comparators, the spec's
interaction contrasts, and a ledger of failed, held and unfinished arms. Descriptive (spec §1 l.73):
patient-cluster paired bootstrap conditional on fixed supports/endpoints, small cohort, overlapping folds.

    python scripts/report.py --runs /work/data/clean/runs --logs /work/data/logs --out /work/data/clean/REPORT.md

Contrasts (each on folds where every cell has all rows; per row, then the §1 patient grouping):
  CRR x Dice      C04 - B07 - C03 + B00                       (spec §4 C04 row)
  I01 FG CE       [I01-B01 - C01] - [B01 - B00]               (spec §4 I01)
  I01 PCM-FG      [I01-P03-s500 - C01] - [P03-s500 - B00]
  P10 package     P10-s500 - C04, P10s-s500 - C04, P10-s500 - P10s-s500
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cleanroom import arms as arm_registry  # noqa: E402
from cleanroom.eval.stats import pair_rows, summarize  # noqa: E402
from compare import rows as arm_rows  # noqa: E402

FOLDS = (0, 1, 2, 3, 4)
INTERACTIONS = {
    "CRR x Dice (C04 - B07 - C03 + B00)": [("C04", 1), ("B07", -1), ("C03", -1), ("B00", 1)],
    "I01 FG CE ([I01-B01 - C01] - [B01 - B00])": [("I01-B01", 1), ("C01", -1), ("B01", -1), ("B00", 1)],
    "I01 PCM-FG ([I01-P03-s500 - C01] - [P03-s500 - B00])": [("I01-P03-s500", 1), ("C01", -1), ("P03-s500", -1),
                                                              ("B00", 1)],
}


def _key(r):
    return (r["fold"], r["query"], r["organ"])


def complete_folds(rows):
    by = {}
    for r in rows:
        by.setdefault(r["fold"], 0)
        by[r["fold"]] += 1
    return {f for f, n in by.items() if n == 16}


def pairwise(cand, ctrl):
    a, b = arm_rows(RUNS, cand), arm_rows(RUNS, ctrl)
    folds = sorted(complete_folds(a) & complete_folds(b))
    if not folds:
        return None
    a = [r for r in a if r["fold"] in folds]
    b = [r for r in b if r["fold"] in folds]
    pairs = pair_rows(a, b)
    return folds, {g: summarize(pairs, sel) for g, sel in (("seen", lambda p: p["seen"]),
                                                          ("unseen", lambda p: not p["seen"]))}


def interaction(cells):
    data = {arm: {_key(r): r for r in arm_rows(RUNS, arm)} for arm, _ in cells}
    folds = None
    for arm, _ in cells:
        f = complete_folds(data[arm].values())
        folds = f if folds is None else folds & f
    if not folds:
        return None
    pairs = []
    for k, r0 in data[cells[0][0]].items():
        if k[0] not in folds:
            continue
        if any(data[arm][k]["support_slice"] != r0["support_slice"] for arm, _ in cells):
            raise ValueError(f"{k}: different support slices across cells")
        delta = sum(sign * 100 * data[arm][k]["dice"] for arm, sign in cells)
        pairs.append({"patient": r0["query"], "fold": r0["fold"], "organ": r0["organ"], "seen": r0["seen"],
                      "delta": delta, "cand": r0, "ctrl": data[cells[-1][0]][k]})
    out = {}
    for g, sel in (("seen", lambda p: p["seen"]), ("unseen", lambda p: not p["seen"])):
        s = summarize(pairs, sel)
        s.pop("pooled_dice", None)      # pooled Dice of one cell pair is not the interaction
        out[g] = s
    return sorted(folds), out


def fmt(s):
    if not s or not s.get("n_patients"):
        return "–"
    return (f"{s['mean_delta']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] "
            f"W/L {s['wins']}/{s['losses']} (n={s['n_patients']})")


def ledger(logs):
    """Failed or held jobs from the queue logs (training+scoring jobs clean-q-*, readouts clean-r-*)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(logs, "clean-[qr]-*.log"))):
        name = os.path.basename(p)[len("clean-"):-len(".log")]
        m = re.match(r"[qr]-(.+)-f(\d)$", name)
        if not m:
            continue
        text = open(p, errors="replace").read()
        err = [ln for ln in text.splitlines() if re.search(r"(Error|SystemExit|Traceback)", ln)]
        if err:
            arm, f = m.group(1), int(m.group(2))
            last = re.sub(r"^\S+ std\w+ [PF] ", "", err[-1]).strip()
            out.setdefault(arm, {})[f] = last[:200]
    return out


def readback_section(path):
    """Spec §8 readback table from scripts/readback.py's summary, if present."""
    if not os.path.exists(path):
        return ["", "## Readback", "", "readback.json not found; run scripts/readback.py.", ""]
    d = json.load(open(path))
    out = ["", "## Readback (spec §8)", "",
           "Per arm over its scored folds: continuation updates executed (min across folds, of 5,000), "
           "journal lines repeated by a resume, whether every fold's bound manifest hash, 15k checkpoint and arm "
           "digest match, EP2 rows (of 80), auxiliary active fraction and median lambda, for sham arms the "
           "fraction of steps where the shifted reference differed from the true one, and the largest Sinkhorn "
           "marginal residual.", "",
           "| Arm | Folds | Updates | Repeats | Hash/ckpt/digest | EP2 rows | Aux active | λ median | "
           "Sham changed | Max plan residual |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, fs in sorted(d["arms"].items()):
        js = [f["journal"] for f in fs.values() if f["journal"]]
        ok = all(f["manifest_hash_ok"] and f["checkpoint_ok"] and f["arm_digest_ok"] for f in fs.values())
        rows = sum(f["ep2_rows"] for f in fs.values())
        upd = min(j["executed"] for j in js) if js else "–"
        rep = sum(j["repeated_lines"] for j in js) if js else "–"
        aux = [t for j in js for t in j["aux"]]
        act = f"{min(t['active_frac'] for t in aux):.3f}" if aux else "–"
        lam = [t["lam"]["median"] for t in aux if t["lam"]]
        lam = f"{float(np.median(lam)):.3g}" if lam else "–"
        pcm = [j["pcm"] for j in js if j.get("pcm")]
        sham = [p["ref_changed_frac"] for p in pcm if p.get("ref_changed_frac") is not None]
        sham = f"{min(sham):.3f}–{max(sham):.3f}" if sham else "–"
        res = f"{max(p['plan_residual_max'] for p in pcm):.1e}" if pcm else "–"
        out.append(f"| {arm} | {len(fs)} | {upd} | {rep} | {'yes' if ok else 'NO'} | {rows}/{16 * len(fs)} | "
                   f"{act} | {lam} | {sham} | {res} |")
    out += ["", "Continuation streams (episodes 10,000–14,999): distinct source planes and support/query pairs.", "",
            "| Stream / fold | Distinct planes | Distinct pairs | Manifest sha256 |", "|---|---|---|---|"]
    for k, v in sorted(d["streams"].items()):
        out.append(f"| {k} | {v['distinct_planes']} | {v['distinct_pairs']} | `{v['manifest_sha256'][:16]}` |")
    return out + [""]


def main():
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    RUNS = a.runs
    table = arm_registry.all_arms()
    done = {k for k in table if any(arm_rows(RUNS, k))}
    lines = ["# Stage 1 results (right kidney held out, Setting 2, EP2)", "",
             "Paired candidate − comparator Dice in points, mean over query patients, patient-cluster bootstrap "
             "95% CI (10,000 resamples, seed 2024), W/L = patients better/worse. Descriptive only: conditional on "
             "the fixed supports and 15k endpoints, 19 query patients, overlapping training folds. Only folds "
             "where both arms have all 16 rows are used.", ""]
    res = {"pairs": {}, "interactions": {}, "ledger": {}}
    lines += ["## Arms against their matched comparators", "",
              "| Arm | Comparator | Folds | Seen organs | Unseen right kidney |", "|---|---|---|---|---|"]
    for k in sorted(done):
        rec = arm_registry.resolve(k)
        comps = [c for c in rec["comparators"] if c in done] or (["B00"] if k != "B00" and "B00" in done else [])
        if rec["kind"] == "frozen" and rec.get("parent") in done and rec["parent"] not in comps:
            comps = [rec["parent"]] + comps
        for c in comps:
            r = pairwise(k, c)
            if r is None:
                continue
            folds, s = r
            res["pairs"][f"{k} - {c}"] = {"folds": folds, **s}
            lines.append(f"| {k} | {c} | {len(folds)} | {fmt(s['seen'])} | {fmt(s['unseen'])} |")
    lines += ["", "## Interaction contrasts", "", "| Contrast | Folds | Seen organs | Unseen right kidney |",
              "|---|---|---|---|"]
    for name, cells in INTERACTIONS.items():
        if not all(arm in done for arm, _ in cells):
            lines.append(f"| {name} | – | not all cells finished | |")
            continue
        r = interaction(cells)
        if r is None:
            continue
        folds, s = r
        res["interactions"][name] = {"folds": folds, **s}
        lines.append(f"| {name} | {len(folds)} | {fmt(s['seen'])} | {fmt(s['unseen'])} |")
    lines += readback_section(os.path.join(RUNS, "readback.json"))
    led = ledger(a.logs)
    res["ledger"] = led
    lines += ["", "## Failed jobs (kept as recorded failures)", "", "| Arm | Folds | Last error |", "|---|---|---|"]
    for arm, fs in sorted(led.items()):
        lines.append(f"| {arm} | {','.join(map(str, sorted(fs)))} | {next(iter(fs.values()))} |")
    train = [k for k in table if arm_registry.resolve(k)["kind"] == "train"]
    not_run = sorted(k for k in train if k not in done and k not in led)
    lines += ["", f"## Not run within the Stage-1 time budget ({len(not_run)} training arms)", "",
              "The queue ran in priority order (deploy/queue_arms.txt) for the agreed 5-6 h window; these arms "
              "were not started or did not finish and have no EP2 rows.", "", ", ".join(not_run), ""]
    res["not_finished"] = not_run
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(lines))


RUNS = None
if __name__ == "__main__":
    main()
