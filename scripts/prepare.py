"""Build the per-fold cache and frozen manifest for Stage 1 (right kidney held out, Setting 2).

    python scripts/prepare.py --raw /work/data/chaos_raw/Train_Sets/MR --out /work/data/clean/cache \
        [--folds 0 1 2 3 4] [--updates 15000] [--workers 8]

Writes, per patient, the 3D region map of its Setting-2 eligible planes (cached once: eligibility for a
fixed held-out organ is a property of the patient), and per fold the EP2 roles, the frozen 15k-episode
manifest (SSL rule ssl-admissibility-v2: proposals conditioned on admissibility at preparation time), the
rejected-proposal log, its validation result and a receipt with source and manifest hashes. Use a fresh
--out directory: caches and manifests built under an earlier SSL rule are not reused. An invalid frozen
draw makes the fold fail with the episode IDs; nothing is resampled at training time.

    python scripts/prepare.py --out /work/data/clean/cache --streams B09 B11 B12a B12b [--folds ...]

builds continuation-stream variants (cleanroom.data.streams) on an existing cache: per fold it loads the
frozen default manifest (hash checked against the receipt, never rewritten), builds and validates each
variant, writes manifest-<NAME>.jsonl and rejected-<NAME>.jsonl and records receipt["streams"][NAME].
Patient caches are reused as they are; B09 adds per-patient 2D region maps patients/<pid>-fz2d.npz.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom.data import manifest as mf  # noqa: E402
from cleanroom.data import streams as st  # noqa: E402
from cleanroom.data.supervoxel2d import region_map2d  # noqa: E402
from cleanroom.data.folds import all_folds  # noqa: E402
from cleanroom.data.preprocess import prepare_training_scan  # noqa: E402
from cleanroom.data.raw import list_patients, read_patient  # noqa: E402
from cleanroom.data.supervoxel3d import RULE, region_map, ssl_pairs  # noqa: E402

HELDOUT = 2


def tree_hash(root, pid):
    h = hashlib.sha256()
    pdir = os.path.join(root, str(pid), "T2SPIR")
    for sub in ("DICOM_anon", "Ground"):
        for f in sorted(os.listdir(os.path.join(pdir, sub))):
            with open(os.path.join(pdir, sub, f), "rb") as fh:
                h.update(f.encode())
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def patient_cache(args):
    raw, out, pid = args
    path = os.path.join(out, "patients", f"{pid}.npz")
    if os.path.exists(path):
        return pid, path
    prep = prepare_training_scan(read_patient(raw, pid), HELDOUT)
    regions, runs, info = region_map(prep)
    pairs = ssl_pairs(regions, runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, image=prep["image"], label=prep["label"], eligible=prep["eligible"],
                        regions=regions, runs=np.array(runs), z_pos=prep["z_pos"],
                        spacing_eff=np.array(prep["spacing_eff"]), stats=np.array(prep["stats"]),
                        pairs=json.dumps({str(k): v for k, v in pairs.items()}), source=tree_hash(raw, pid),
                        ssl_rule=RULE, graph_range=np.array(info["graph_range"]),
                        body_pixels=json.dumps({str(k): v for k, v in info["body_pixels"].items()}))
    os.replace(tmp, path)
    return pid, path


def load_patient(path):
    d = np.load(path, allow_pickle=False)
    prep = {k: d[k] for k in ("image", "label", "eligible", "z_pos")}
    prep["spacing_eff"] = tuple(d["spacing_eff"].tolist())
    if "ssl_rule" not in d or str(d["ssl_rule"]) != RULE:
        raise SystemExit(f"{path}: cache not built under {RULE}; rebuild into a fresh --out")
    pairs = {int(k): v for k, v in json.loads(str(d["pairs"])).items()}
    return prep, d["regions"], pairs, str(d["source"])


def fz2d_cache(args):
    out, pid = args
    path = st.fz2d_path(out, pid)
    if not os.path.exists(path):
        prep, regions, _, _ = load_patient(os.path.join(out, "patients", f"{pid}.npz"))
        st.save_fz2d(path, region_map2d(prep["image"], prep["eligible"], regions))
    return pid


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def build_streams(a):
    for fold in a.folds:
        fdir = os.path.join(a.out, f"fold{fold}")
        receipt = json.load(open(os.path.join(fdir, "receipt.json")))
        base = [json.loads(line) for line in open(os.path.join(fdir, "manifest.jsonl"))]
        if mf.digest(base) != receipt["manifest_sha256"]:
            raise SystemExit(f"fold {fold}: default manifest hash differs from the receipt")
        if receipt["invalid"]:
            raise SystemExit(f"fold {fold}: default manifest has invalid draws")
        pids = receipt["fold"]["train"]
        preps, regions, pools, sources = {}, {}, {}, {}
        for pid in pids:
            preps[pid], regions[pid], pools[pid], sources[pid] = load_patient(
                os.path.join(a.out, "patients", f"{pid}.npz"))
        if sources != {int(k) if isinstance(k, str) else k: v for k, v in receipt["sources"].items()}:
            raise SystemExit(f"fold {fold}: patient cache sources differ from the receipt")
        regions2d = None
        if any(n in st.NEEDS_2D for n in a.streams):
            with ProcessPoolExecutor(a.workers) as ex:
                list(ex.map(fz2d_cache, [(a.out, pid) for pid in pids]))
            regions2d = st.load_fz2d(a.out, pids)
        failed = []
        for name in a.streams:
            eps, rejected, bad, summary = st.build_stream(name, fold, base, preps, regions, pools, a.fork, regions2d)
            with open(os.path.join(fdir, f"rejected-{name}.jsonl"), "w") as f:
                for r in rejected:
                    f.write(json.dumps(r, sort_keys=True) + "\n")
            with open(os.path.join(fdir, f"manifest-{name}.jsonl"), "w") as f:
                for ep in eps:
                    f.write(json.dumps(ep, sort_keys=True) + "\n")
            srec = {"manifest_sha256": mf.digest(eps), "base_manifest_sha256": receipt["manifest_sha256"],
                    "invalid": bad, "rejections": mf.rejection_summary(rejected), **summary}
            if name in st.NEEDS_2D:
                srec["fz2d_sha256"] = {str(p): hashlib.sha256(np.ascontiguousarray(regions2d[p]).tobytes()).hexdigest()
                                       for p in pids}
            receipt.setdefault("streams", {})[name] = srec
            print(f"fold {fold} stream {name}: changed {summary['changed_slots']} of {len(eps) - a.fork} "
                  f"continuation slots | rejected proposals {len(rejected)} | invalid {len(bad)}")
            if bad:
                failed.append((name, bad[:5]))
        write_json(receipt, os.path.join(fdir, "receipt.json"))
        if failed:
            raise SystemExit(f"fold {fold}: invalid stream draws {failed}")


def check_projections(a):
    """Validate the frozen default manifest (and any built stream variants) under extra ALP projections,
    recording receipt["projection_checks"][stream][mode] = {"invalid": [...]} (spec §1 admissibility rule 3:
    an arm with another declared projection, e.g. B05 bilinear, may only run on a manifest that passes it).
    The manifests themselves are not changed."""
    for fold in a.folds:
        fdir = os.path.join(a.out, f"fold{fold}")
        receipt = json.load(open(os.path.join(fdir, "receipt.json")))
        pids = receipt["fold"]["train"]
        preps, regions = {}, {}
        for pid in pids:
            preps[pid], regions[pid], _, _ = load_patient(os.path.join(a.out, "patients", f"{pid}.npz"))
        names = ["default"] + sorted(receipt.get("streams", {}))
        for name in names:
            path = os.path.join(fdir, "manifest.jsonl" if name == "default" else f"manifest-{name}.jsonl")
            eps = [json.loads(line) for line in open(path)]
            pp, rr = (preps, regions) if name == "default" else st.inputs_for_run(name, a.out, preps, regions)
            for mode in a.check_projections:
                bad = mf.validate(eps, pp, rr, modes=(mode,))
                receipt.setdefault("projection_checks", {}).setdefault(name, {})[mode] = {
                    "manifest_sha256": mf.digest(eps), "invalid": bad}
                print(f"fold {fold} {name} under {mode}: invalid {len(bad)}")
        write_json(receipt, os.path.join(fdir, "receipt.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--updates", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--streams", nargs="*", default=[], help="build these stream variants on the existing cache")
    ap.add_argument("--fork", type=int, default=st.FORK, help="first continuation slot (smoke tests only)")
    ap.add_argument("--check-projections", nargs="*", default=[], help="validate existing manifests under these ALP projections")
    a = ap.parse_args()
    if a.streams:
        build_streams(a)
    if a.check_projections:
        check_projections(a)
    if a.streams or a.check_projections:
        return
    if not a.raw:
        ap.error("--raw is required to build the cache and default manifests")
    pids = list_patients(a.raw)
    with ProcessPoolExecutor(a.workers) as ex:
        paths = dict(ex.map(patient_cache, [(a.raw, a.out, p) for p in pids]))
    for fd in all_folds(pids):
        if fd["fold"] not in a.folds:
            continue
        preps, regions, pools, sources = {}, {}, {}, {}
        for pid in fd["train"]:
            preps[pid], regions[pid], pools[pid], sources[pid] = load_patient(paths[pid])
        fdir = os.path.join(a.out, f"fold{fd['fold']}")
        os.makedirs(fdir, exist_ok=True)
        eps, rejected = mf.build(fd["fold"], preps, pools, regions, a.updates)
        with open(os.path.join(fdir, "rejected.jsonl"), "w") as f:
            for r in rejected:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        bad = mf.validate(eps, preps, regions)
        with open(os.path.join(fdir, "manifest.jsonl"), "w") as f:
            for ep in eps:
                f.write(json.dumps(ep, sort_keys=True) + "\n")
        receipt = {"fold": fd, "heldout": HELDOUT, "setting": 2, "updates": a.updates, "ssl_rule": RULE,
                   "alp_projections_checked": ["occupancy"], "max_proposals": mf.MAX_PROPOSALS,
                   "rejections": mf.rejection_summary(rejected),
                   "manifest_sha256": mf.digest(eps), "sources": sources,
                   "n_ssl": sum(e["type"] == "ssl" for e in eps),
                   "distinct_planes": len({(e[v]["pid"], e[v]["plane"]) for e in eps for v in ("support", "query")}),
                   "eligible_planes": {p: int(preps[p]["eligible"].sum()) for p in preps},
                   "ssl_regions": {p: len(pools[p]) for p in pools}, "invalid": bad}
        with open(os.path.join(fdir, "receipt.json"), "w") as f:
            json.dump(receipt, f, indent=1)
        print(f"fold {fd['fold']}: support {fd['support']} queries {fd['queries']} | {receipt['n_ssl']} SSL / "
              f"{a.updates} | distinct planes {receipt['distinct_planes']} | rejected proposals "
              f"{len(rejected)} in {receipt['rejections']['slots_with_rejections']} slots | invalid {len(bad)}")
        if bad:
            raise SystemExit(f"fold {fd['fold']}: {len(bad)} invalid frozen draws, first {bad[:5]}")


if __name__ == "__main__":
    main()
