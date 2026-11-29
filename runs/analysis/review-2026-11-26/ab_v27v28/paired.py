"""Paired held-% differences, bootstrap 95% CIs, for v27/v28 against their parents and DLS.

Reads every robust.py CSV given on the command line (the problems are fixed, so rows from
different runs pair up by problem id). Same method as ../ab_v25v26/paired.py.

Usage (from the review folder):
    python ab_v27v28/paired.py ab_v27v28/heldout_*.csv ab_v25v26/heldout_*.csv dls_fitted/heldout_*.csv \
        naive/heldout_*.csv
"""

import csv
import sys

import numpy as np


#: (A, B) controller pairs to compare, as robust.py names them.
PAIRS = [
    ("file:v28_avg10", "file:v26_160_avg10"),
    ("file:v27_avg10", "file:v25_160_avg10"),
    ("file:v28_avg10", "file:v27_avg10"),
    ("file:v28_avg10", "file:v22_sw_avg10"),
    ("file:v28_avg10", "dls:g0.3"),
    # Naive pseudo-inverse IK (../naive/), at its textbook gain 0.5 and at DLS's retuned 0.3.
    ("file:v28_avg10", "naive"),
    ("file:v28_avg10", "dls:g0.3_d0_cnone"),
    ("dls:g0.3", "dls:g0.3_d0_cnone"),
]

#: Bootstrap resamples per difference. More = steadier interval ends, slower.
BOOT = 2000


rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path))]


def held(servo: str, condition: str, controller: str) -> np.ndarray:
    """Held flags (1.0 / 0.0) for one controller, sorted by problem id; empty if not run."""
    picked = sorted(
        (int(r["id"]), r["held"] == "True")
        for r in rows
        if r["servo"] == servo and r["condition"] == condition and r["controller"] == controller
    )

    return np.array([flag for _, flag in picked], dtype=float)


rng = np.random.default_rng(0)

for servo in ("ideal", "fitted"):
    for condition in ("nominal", "cmd1"):
        for a, b in PAIRS:
            held_a = held(servo, condition, a)
            held_b = held(servo, condition, b)
            if len(held_a) == 0 or len(held_a) != len(held_b):
                print(f"{servo:6s} {condition:8s} {a} - {b}: missing ({len(held_a)} vs {len(held_b)})")
                continue

            diff = held_a - held_b
            boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOT)]
            low, high = np.percentile(boot, [2.5, 97.5])

            print(f"{servo:6s} {condition:8s} {a[5:] if a.startswith('file:') else a:12s} - "
                  f"{b[5:] if b.startswith('file:') else b:16s} {100 * diff.mean():+6.1f} "
                  f"[{100 * low:+.1f}, {100 * high:+.1f}]  only A {int((diff > 0).sum())}, "
                  f"only B {int((diff < 0).sum())}")
