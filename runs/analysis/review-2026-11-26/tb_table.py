"""Print binned means of cached TensorBoard scalars for some runs.

Usage: python tb_table.py TB.pkl BIN_M LO_M HI_M "run1,run2" "tag1,tag2,..."
"""

import pickle
import sys

import numpy as np

path, bin_m, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
runs, tags = sys.argv[5].split(","), sys.argv[6].split(",")
data = pickle.load(open(path, "rb"))

for run in runs:
    series = data[run]
    print(f"=== {run}")
    print("bin_M " + " ".join(f"{t.split('/')[-1][:11]:>11s}" for t in tags))
    start = lo

    while start < hi:
        cells = []

        for tag in tags:
            values = [v for s, v, _ in series.get(tag, []) if start * 1e6 < s <= (start + bin_m) * 1e6]
            cells.append(f"{np.mean(values):11.4g}" if values else f"{'-':>11s}")

        if any(c.strip() != "-" for c in cells):
            print(f"{start:5.0f} " + " ".join(cells))

        start += bin_m
