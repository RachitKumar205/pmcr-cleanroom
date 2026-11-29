"""Paired EP2 summaries (spec §1): per-organ paired candidate-minus-control deltas, then seen and unseen
summaries that average applicable rows within each query patient before averaging patients. Uncertainty
is a patient-cluster paired percentile bootstrap (10,000 resamples, seed 2024, 95%), resampling patients
with all their fold/organ rows. Also: leave-one-patient-out range and pooled-count Dice. Descriptive only:
conditional on the fixed supports and endpoints, small cohort, overlapping training folds.
"""
import numpy as np

N_BOOT, SEED = 10_000, 2024


def _key(r):
    return (r["fold"], r["query"], r["organ"])


def pair_rows(cand, ctrl):
    c = {_key(r): r for r in ctrl}
    out = []
    for r in cand:
        k = _key(r)
        if k not in c:
            raise ValueError(f"control lacks row {k}")
        if r["support_slice"] != c[k]["support_slice"]:
            raise ValueError(f"row {k}: different support slices")
        out.append({"patient": r["query"], "fold": r["fold"], "organ": r["organ"], "seen": r["seen"],
                    "delta": 100 * (r["dice"] - c[k]["dice"]), "cand": r, "ctrl": c[k]})
    if len(out) != len(ctrl):
        raise ValueError("candidate and control row sets differ")
    return out


def _patient_means(pairs):
    by = {}
    for p in pairs:
        by.setdefault(p["patient"], []).append(p["delta"])
    return {k: float(np.mean(v)) for k, v in by.items()}


def _pooled(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def summarize(pairs, select=None):
    sel = [p for p in pairs if select is None or select(p)]
    pm = _patient_means(sel)
    pats = sorted(pm)
    if not pats:
        return {"n_rows": 0, "n_patients": 0}
    vals = np.array([pm[k] for k in pats])
    rng = np.random.default_rng(SEED)
    boots = np.array([vals[rng.integers(len(vals), size=len(vals))].mean() for _ in range(N_BOOT)])
    loo = [float(np.delete(vals, i).mean()) for i in range(len(vals))] if len(vals) > 1 else []
    return {"n_rows": len(sel), "n_patients": len(pats), "mean_delta": float(vals.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wins": int((vals > 0).sum()), "losses": int((vals < 0).sum()),
            "loo_range": [min(loo), max(loo)] if loo else None,
            "pooled_dice": {"cand": _pooled([p["cand"] for p in sel]), "ctrl": _pooled([p["ctrl"] for p in sel])},
            "per_patient": dict(zip(pats, vals.tolist()))}


def report(cand, ctrl):
    pairs = pair_rows(cand, ctrl)
    out = {k: s for k, s in (("seen", summarize(pairs, lambda p: p["seen"])),
                             ("unseen", summarize(pairs, lambda p: not p["seen"]))) if s["n_patients"]}
    for o in sorted({p["organ"] for p in pairs}):
        out[f"organ{o}"] = summarize(pairs, lambda p, o=o: p["organ"] == o)
    return out
