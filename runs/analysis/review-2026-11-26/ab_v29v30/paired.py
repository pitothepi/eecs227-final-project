"""Paired held-% differences, bootstrap 95% CIs, for v29/v30 against v28, each other and DLS.

Reads every robust.py CSV given on the command line (the problems are fixed, so rows from
different runs pair up by problem id). Same method as ../ab_v27v28/paired.py. Also prints, per
controller, the median final error of held episodes, mean flips/s, and how the reached-but-not-
held episodes spent their last second (share of ticks inside tolerance).

Usage (from the review folder):
    python ab_v29v30/paired.py ab_v29v30/heldout_*.csv ab_v27v28/heldout_*.csv dls_fitted/heldout_*.csv
"""

import csv
import sys

import numpy as np


#: (A, B) controller pairs to compare, as robust.py names them.
PAIRS = [
    ("file:v29_avg10", "file:v28_avg10"),
    ("file:v30_avg10", "file:v29_avg10"),
    ("file:v30_avg10", "file:v28_avg10"),
    ("file:v29_avg10", "dls:g0.3"),
]

#: Controllers to describe one by one.
SINGLES = ["file:v28_avg10", "file:v29_avg10", "file:v30_avg10", "dls:g0.3"]

#: Bootstrap resamples per difference. More = steadier interval ends, slower.
BOOT = 2000


rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path))]


def pick(servo: str, condition: str, controller: str) -> list[dict]:
    """One controller's rows for a servo and condition, sorted by problem id."""
    chosen = [
        r for r in rows
        if r["servo"] == servo and r["condition"] == condition and r["controller"] == controller
    ]

    return sorted(chosen, key=lambda r: int(r["id"]))


def held(servo: str, condition: str, controller: str) -> np.ndarray:
    """Held flags (1.0 / 0.0) for one controller, sorted by problem id; empty if not run."""
    return np.array([r["held"] == "True" for r in pick(servo, condition, controller)], dtype=float)


def describe(servo: str, condition: str, controller: str) -> None:
    """Print held %, median final error of held episodes, flips/s, and the near-misses."""
    chosen = pick(servo, condition, controller)
    if not chosen:
        return

    is_held = np.array([r["held"] == "True" for r in chosen])
    is_reached = np.array([r["reached"] == "True" for r in chosen])
    final_mm = np.array([float(r["final_mm"]) for r in chosen])
    flips = np.array([float(r["flips"]) for r in chosen])
    within = np.array([float(r["within_frac"]) for r in chosen])
    near_miss = is_reached & ~is_held

    print(f"{servo:6s} {condition:8s} {controller:16s} held {100 * is_held.mean():5.1f}  "
          f"final mm (held) {np.median(final_mm[is_held]) if is_held.any() else float('nan'):4.1f}  "
          f"flips {flips.mean():5.2f}  reached-not-held {near_miss.sum():3d} "
          f"(median share inside {np.median(within[near_miss]) if near_miss.any() else float('nan'):.2f})")


rng = np.random.default_rng(0)

for servo in ("ideal", "fitted"):
    for condition in ("nominal", "cmd1"):
        for controller in SINGLES:
            describe(servo, condition, controller)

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
        print()
