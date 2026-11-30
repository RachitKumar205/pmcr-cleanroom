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


DIAG_KEYS = {
    "PM12-s500": ["true_minus_flat", "true_minus_shift_mean", "scores.true"],
    "PM03-support_only-s500": ["err_support_only_minus_truncated", "scoring.raw.auc", "scoring.truncated.auc",
                               "scoring.support_only.auc"],
}


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
            out[f"{prefix}{k}"] = float(v)
    return out


def _desc(v):
    if not v:
        return "–"
    a = np.asarray(v, dtype=float)
    return f"{a.mean():+.4g} (median {np.median(a):+.4g}, n={len(a)})"


def diagnostics_section(runs):
    """Frozen non-EP2 diagnostics, reported apart from efficacy (spec §8): per-episode values pooled over folds."""
    def load(arm):
        out = []
        for p in sorted(glob.glob(os.path.join(runs, "fold*", "readouts", arm, "diagnostic.json"))):
            out.append(json.load(open(p)))
        return out
    lines = ["", "## Frozen diagnostics (not EP2, not efficacy)", "",
             "Development episodes of each fold's continuation manifest (training lineage, exposed), frozen parent "
             "checkpoint. Values are pooled over folds' episodes, which are not independent; descriptive only.", ""]
    for arm, keys in DIAG_KEYS.items():
        ds = load(arm)
        if not ds:
            continue
        eps = [e for d in ds for e in d["episodes"]]
        fails = sum(len(d["failures"]) for d in ds)
        lines += [f"**{arm}** (parent {ds[0]['parent']}, {len(ds)} folds, {len(eps)} episodes, {fails} failures)", "",
                  "| Quantity | Mean (median, n) |", "|---|---|"]
        for k in keys:
            lines.append(f"| {k} | {_desc([_flat(e['values']).get(k) for e in eps if k in _flat(e['values'])])} |")
        lines.append("")
    ds = load("G11f")
    if ds:
        eps = [e for d in ds for e in d["episodes"]]
        fails = sum(len(d["failures"]) for d in ds)
        lines += [f"**G11f** support composition (spec/g11f-definition.md; parent {ds[0]['parent']}, {len(ds)} folds, "
                  f"{len(eps)} eval episodes, {fails} failures). Deltas are condition − control at the same query "
                  "and per-class anchor count; never-win counts distinct anchor identities.", "",
                  "| Condition | ok / n/a / no donor 2 | Δ AUC margin | Δ FG margin | Δ BG margin | "
                  "Modes never winning (stressed class) |", "|---|---|---|---|---|---|"]
        for name in ds[0]["conditions"][1:]:
            cs = [e["values"]["conditions"][name] for e in eps]
            ok = [c for c in cs if c["status"] == "ok"]
            st = [c["status"] for c in cs]
            cls = name[:2] if name[:2] in ("fg", "bg") else None
            mn = ([len(c["scores"][f"{cls}_modes_never_win"]) for c in ok] if cls else
                  [len(c["scores"]["fg_modes_never_win"]) + len(c["scores"]["bg_modes_never_win"]) for c in ok])
            lines.append(f"| {name} | {st.count('ok')} / {st.count('not_applicable')} / {st.count('no_second_donor')} | "
                         + " | ".join(_desc([c["delta"][k] for c in ok if k in c["delta"]])
                                      for k in ("auc_margin", "fg_margin_mean", "bg_margin_mean"))
                         + f" | {_desc(mn)} |")
        two = [e["values"]["conditions"]["two_donor"] for e in eps]
        two = [c for c in two if c["status"] == "ok"]
        if two:
            lines += ["", "Two-donor win share of donor-2 anchors: FG "
                      + _desc([c["scores"]["fg_donor2_win_share"] for c in two]) + "; BG "
                      + _desc([c["scores"]["bg_donor2_win_share"] for c in two]) + "."]
        lines.append("")
    if load("G11"):
        lines += ["**G11 (provisional, not a G11 result).** `readouts/G11/diagnostic.json` is an earlier "
                  "closest-declared-version run whose donor selection, mode assignment and replacement were not frozen "
                  "as the G11 decision requires (spec/stage1-interpretation-decisions.md). It is kept as an artifact "
                  "and not reported; G11f is the frozen definition.", ""]
    return lines


ORGAN_NAMES = {1: "liver", 2: "right kidney (unseen)", 3: "left kidney", 4: "spleen"}


def b13_section(runs, res):
    """Addendum (spec/b13-negative-query.md): B13 vs B00 slice split, pooled over folds with both splits."""
    folds = [f for f in range(5) if all(os.path.exists(os.path.join(runs, f"fold{f}", a, "ep2", "slice_split.json"))
                                        for a in ("B00", "B13"))]
    if not folds:
        return []
    lines = ["", "## Addendum: B13 negative-query arm (post hoc, exploratory)", "",
             "Defined in spec/b13-negative-query.md after the Stage-1 outcomes were seen; not ranked with the "
             "prospective arms. The primary B13 − B00 EP2 contrast is in the table above. Below, the predeclared "
             f"diagnostic from saved predictions, pooled over folds {folds}: false-positive voxels on query slices "
             "without the target versus with it, target-absent slices with any false positive, and voxel recall.", "",
             "| Organ | Arm | FP on absent slices | FP on present slices | Absent slices with FP | Recall | Mean Dice |",
             "|---|---|---|---|---|---|---|"]
    out = {}
    for organ, name in ORGAN_NAMES.items():
        for arm in ("B00", "B13"):
            rows = [r for f in folds for r in json.load(open(os.path.join(runs, f"fold{f}", arm, "ep2",
                                                                          "slice_split.json")))["rows"]
                    if r["organ"] == organ]
            tp, fn = sum(r["tp"] for r in rows), sum(r["fn"] for r in rows)
            v = {"fp_absent": sum(r["fp_absent"] for r in rows), "fp_present": sum(r["fp_present"] for r in rows),
                 "absent_slices_with_fp": sum(r["absent_slices_with_fp"] for r in rows),
                 "n_absent_slices": sum(r["n_absent_slices"] for r in rows),
                 "recall": tp / (tp + fn) if tp + fn else None,
                 "mean_dice": 100 * sum(r["dice"] for r in rows) / len(rows)}
            out[f"{organ}/{arm}"] = v
            lines.append(f"| {name} | {arm} | {v['fp_absent']:,} | {v['fp_present']:,} | "
                         f"{v['absent_slices_with_fp']}/{v['n_absent_slices']} | {v['recall']:.3f} | "
                         f"{v['mean_dice']:.1f} |")
    res["b13_slice_split"] = {"folds": folds, **out}
    return lines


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
    for rd in sorted({os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "fold*", "readouts", "CR09-*-from-*-into-*"))}):
        base, rest = rd.split("-from-", 1)
        donor, recipient = rest.split("-into-", 1)
        for c in [recipient, donor]:
            if c not in done:
                continue
            r = pairwise(rd, c)
            if r is None:
                continue
            folds, s = r
            res["pairs"][f"{rd} - {c}"] = {"folds": folds, **s}
            lines.append(f"| {rd} | {c} | {len(folds)} | {fmt(s['seen'])} | {fmt(s['unseen'])} |")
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
    lines += diagnostics_section(RUNS)
    lines += b13_section(RUNS, res)
    led = ledger(a.logs)
    res["ledger"] = led
    lines += ["", "## Failed jobs (kept as recorded failures)", "", "| Arm | Folds | Last error |", "|---|---|---|"]
    for arm, fs in sorted(led.items()):
        lines.append(f"| {arm} | {','.join(map(str, sorted(fs)))} | {next(iter(fs.values()))} |")
    train = [k for k in table if arm_registry.resolve(k)["kind"] == "train" and k != "B13"]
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
