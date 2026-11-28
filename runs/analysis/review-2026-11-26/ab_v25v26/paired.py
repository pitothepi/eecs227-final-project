"""Paired held-% differences with bootstrap 95% CIs from the robust_servo CSVs."""
import csv, sys
import numpy as np
rows = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]
def held(servo, cond, c):
    sel = sorted((int(r["id"]), r["held"] == "True") for r in rows
                 if r["servo"] == servo and r["condition"] == cond and r["controller"] == c)
    return np.array([h for _, h in sel], dtype=float)
rng = np.random.default_rng(0)
pairs = [("v26_160_avg10", "v24_160_avg10"), ("v25_160_avg10", "v22_160_avg10"),
         ("v26_160_avg10", "v22_sw_avg10")]
for servo in ("ideal", "fitted"):
    for cond in ("nominal", "cmd1"):
        for a, b in pairs:
            d = held(servo, cond, "file:" + a) - held(servo, cond, "file:" + b)
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{servo:6s} {cond:8s} {a[:3]} - {b[:6]:6s} {100*d.mean():+6.1f} [{100*lo:+.1f}, {100*hi:+.1f}]  only A {int((d>0).sum())}, only B {int((d<0).sum())}")
