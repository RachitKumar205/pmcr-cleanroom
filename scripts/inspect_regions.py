"""Read-only description of cached SSL regions on given planes (diagnostic; no labels used beyond the cache).

    python scripts/inspect_regions.py --cache /work/data/clean/cache --pid 19 --planes 25 26 27 28
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--planes", type=int, nargs="+", required=True)
    a = ap.parse_args()
    d = np.load(os.path.join(a.cache, "patients", f"{a.pid}.npz"))
    reg, img, el = d["regions"], d["image"], d["eligible"]
    ids, cnt = np.unique(reg[reg > 0], return_counts=True)
    print(f"pid {a.pid}: {img.shape[0]} planes, {int(el.sum())} eligible, runs {d['runs'].tolist()}, "
          f"{len(ids)} in-body regions, {int((reg == 0).sum())} masked-out px; largest {sorted(cnt.tolist(), reverse=True)[:6]} voxels")
    for z in a.planes:
        r, c = np.unique(reg[z], return_counts=True)
        out = []
        for k in np.argsort(-c)[:3]:
            m = reg[z] == r[k]
            border = int(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum())
            out.append(f"r{r[k]}: {c[k] / m.size:.0%} of plane, mean z {img[z][m].mean():+.2f}, "
                       f"sd {img[z][m].std():.2f}, border px {border}")
        print(f"  plane {z}: " + " | ".join(out))


if __name__ == "__main__":
    main()
