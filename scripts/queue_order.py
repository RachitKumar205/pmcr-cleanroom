"""Print every launchable training arm ID in launch order (spec §8 priority first, then by family/table order).

    python scripts/queue_order.py [--exclude B00 B01]
Clone arms (e.g. CR06-frozen) come last, after their parents. Frozen readouts and deferred arms are not listed.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cleanroom import arms  # noqa: E402

PRIORITY = ["B00", "B01", "P02", "P02s", "P03", "P03s", "P01", "P01s", "B07", "C03", "C04", "C01", "C02", "C05"]
FAMILY_ORDER = ("baseline", "pcm", "crr", "geometry")


def order(exclude=()):
    table = arms.all_arms()
    train = [k for k in table if arms.resolve(k)["kind"] == "train"]
    first = [k for k in PRIORITY if k in train]
    rest = [k for fam in FAMILY_ORDER for k in table if table[k]["family"] == fam and k in train and k not in first]
    seq = first + rest
    clones = [k for k in seq if table[k].get("clone")]
    seq = [k for k in seq if k not in clones] + clones
    return [k for k in seq if k not in exclude]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[])
    for k in order(ap.parse_args().exclude):
        print(k)
