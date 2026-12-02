"""Arm registry (spec §2-§5): every arm is B00 plus explicit overrides, resolved to one flat record.

A family module (baseline, pcm, crr, geometry) defines `ARMS = {id: {...}}` with keys
  switches     dict of overrides of DEFAULTS (dotted names), never partial nested dicts
  comparators  list of matched comparator arm IDs
  kind         "train" (5k continuation from the 10k fork), "frozen" (readout on a trained checkpoint,
               needs `parent`), "deferred" (defined but not launchable: `reason` says why)
  note         short description
  clone        optional {"parent": id, "at": step}: fork from the parent arm's checkpoint at that step
               (whole state: encoder, head incl. memory, aux modules, optimizer, RNG, calibration)
               instead of the 10k base (CR06 frozen-vs-online)
and registers its hooks in `cleanroom.arms.hooks`. `resolve(id)` refuses unknown or unresolved values.

Switches (DEFAULTS = B00):
  alp.mask            occupancy | bilinear           (train and eval)
  alp.global_bg       False | True                   (B10: append mask-weighted global BG prototype)
  loss.ce             plain | ssl_weighted | divided_by_classes | fg_weighted | focal
  loss.ce_w           FG weight for fg_weighted (B02)
  loss.reverse_alignment, loss.dice   False | True
  aux                 tuple of aux terms; each {"name", "params", "weight": {"policy": match25|fixed|ramp,
                      "value"}, "clip": None|float}  (P08: clip lambda*grad(L_aux) to that norm)
  head                None | {"name", "params"}      (feature refiner between encoder and ALP, e.g. CRR)
  train.freeze        None | bn_stats | proj         (B08a/b)
  optim.decay         {} | {group: decay}            (CR05: per head parameter group weight decay)
  optim.decoupled     () | tuple of groups           (CR05 decoupled shrink)
  stream              default | <variant>            (manifest variant name, e.g. B09/B11/B12a/B12b)
  eval.scorer         alp | <registered scorer>      (PM14, G10 frozen inference variants)
  eval.window         2
"""
import copy
import hashlib
import json

DEFAULTS = {
    "alp.mask": "occupancy",
    "alp.global_bg": False,
    "loss.ce": "plain",
    "loss.ce_w": None,
    "loss.reverse_alignment": False,
    "loss.dice": False,
    "aux": (),
    "head": None,
    "train.freeze": None,
    "optim.decay": {},
    "optim.decoupled": (),
    "stream": "default",
    "eval.scorer": "alp",
    "eval.window": 2,
}

BUILTIN_CE = ("plain", "ssl_weighted", "divided_by_classes", "fg_weighted", "focal")
_FAMILIES = ("baseline", "pcm", "crr", "geometry", "xpatient")


def _table():
    import importlib
    table = {}
    for fam in _FAMILIES:
        try:
            mod = importlib.import_module(f"{__name__}.{fam}")
        except ModuleNotFoundError as e:
            if e.name == f"{__name__}.{fam}":
                continue
            raise
        for k, v in mod.ARMS.items():
            if k in table:
                raise ValueError(f"arm {k} defined twice")
            table[k] = {**v, "family": fam}
    return table


def all_arms():
    return _table()


def resolve(arm_id):
    """Flat, fully resolved record for one arm ID (B00 defaults + overrides)."""
    if arm_id == "base":
        return {"id": "base", "kind": "base", "switches": copy.deepcopy(DEFAULTS), "comparators": []}
    table = _table()
    if arm_id not in table:
        raise KeyError(f"unknown arm {arm_id}")
    a = table[arm_id]
    sw = copy.deepcopy(DEFAULTS)
    for k, v in a.get("switches", {}).items():
        if k not in DEFAULTS:
            raise KeyError(f"arm {arm_id}: unknown switch {k}")
        sw[k] = copy.deepcopy(v)
    from . import hooks
    for t in sw["aux"]:
        if t["name"] not in hooks.AUX:
            raise KeyError(f"arm {arm_id}: aux {t['name']} not registered")
        if t["weight"]["policy"] not in ("match25", "fixed", "ramp"):
            raise ValueError(f"arm {arm_id}: weight policy {t['weight']['policy']}")
    if sw["head"] is not None and sw["head"]["name"] not in hooks.HEADS:
        raise KeyError(f"arm {arm_id}: head {sw['head']['name']} not registered")
    if sw["stream"] != "default" and sw["stream"] not in hooks.STREAMS:
        raise KeyError(f"arm {arm_id}: stream {sw['stream']} not registered")
    if sw["loss.ce"] not in BUILTIN_CE and sw["loss.ce"] not in hooks.CE:
        raise KeyError(f"arm {arm_id}: loss.ce {sw['loss.ce']} not registered")
    if sw["eval.scorer"] != "alp" and sw["eval.scorer"] not in hooks.SCORERS:
        raise KeyError(f"arm {arm_id}: scorer {sw['eval.scorer']} not registered")
    rec = {"id": arm_id, "kind": a.get("kind", "train"), "family": a["family"], "switches": sw,
           "comparators": list(a.get("comparators", [])), "note": a.get("note", ""),
           "parent": a.get("parent"), "reason": a.get("reason"), "clone": a.get("clone")}
    if rec["kind"] == "deferred":
        rec["launchable"] = False
    return rec


def digest(rec):
    return hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()


def arm_index(arm_id):
    """Stable small integer per arm ID for seed derivation (fresh head parameters, per-arm draws)."""
    return int(hashlib.sha256(arm_id.encode()).hexdigest()[:8], 16)
