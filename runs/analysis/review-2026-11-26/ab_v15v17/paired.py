"""Seed noise, measured properly: v15 (seed 0) vs v17 (seed 1), same config, both at 100M.

The original comparison (2026-11-24) used one checkpoint per run on the committed benchmark
and found a 13-point gap. Single checkpoints swing by 5-7 points 2M steps apart (REVIEW.md,
section 4), so that gap mixes seed noise with checkpoint noise. This rescores both runs on the
held-out set, with the last 10 checkpoints averaged (82M .. 100M) as well as with the single
100M checkpoints, as paired differences with bootstrap 95% CIs. Same method as
../ab_v27v28/paired.py.

Usage (from the review folder):
    python ab_v15v17/paired.py ab_v15v17/heldout_ideal.csv
"""

import csv
import sys

import numpy as np


#: (A, B) controller pairs to compare, as robust.py names them.
PAIRS = [
    ("file:v15_100_avg10", "file:v17_100_avg10"),  # seed gap, averaged (the fair one)
    ("file:v15_100", "file:v17_100"),              # seed gap, single checkpoints (as in 2026-11)
    ("file:v15_100_avg10", "file:v15_100"),        # what averaging does, seed 0
    ("file:v17_100_avg10", "file:v17_100"),        # what averaging does, seed 1
]

#: Bootstrap resamples per difference. More = steadier interval ends, slower.
BOOT = 2000


rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path))]


def held(condition: str, controller: str) -> np.ndarray:
    """Held flags (1.0 / 0.0) for one controller, sorted by problem id; empty if not run."""
    picked = sorted(
        (int(r["id"]), r["held"] == "True")
        for r in rows
        if r["servo"] == "ideal" and r["condition"] == condition and r["controller"] == controller
    )

    return np.array([flag for _, flag in picked], dtype=float)


rng = np.random.default_rng(0)

for a, b in PAIRS:
    held_a = held("nominal", a)
    held_b = held("nominal", b)
    if len(held_a) == 0 or len(held_a) != len(held_b):
        print(f"{a} - {b}: missing ({len(held_a)} vs {len(held_b)})")
        continue

    diff = held_a - held_b
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])

    print(f"{a[5:]:15s} - {b[5:]:15s} {100 * diff.mean():+6.1f} [{100 * low:+.1f}, "
          f"{100 * high:+.1f}]  only A {int((diff > 0).sum())}, only B {int((diff < 0).sum())}")
