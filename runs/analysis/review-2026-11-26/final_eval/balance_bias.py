"""Does picking the most evenly spread set (pairs.make_pairs) bias the scores? A direct test.

Takes the 415 unmixed problems of heldout_voxel, whose random-start results are known, and draws
40-target sets from them: plain random ones, and the most even of 2,000, by the same rule. If the
rule were biased, the even sets' average score would differ from the score on all 415.
"""

import csv
import gzip
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

import so101ik  # noqa: F401, E402
import numpy as np  # noqa: E402

from so101ik.benchmark import load_benchmark  # noqa: E402
from so101ik.pairs import BALANCE_DRAWS, BALANCE_SLICES, unevenness  # noqa: E402

REPEATS = 300
NAMES = ("dls:g0.3", "file:v31", "file:v35", "file:v36_sw")

problems = load_benchmark(HERE.parent / "heldout_voxel.npz")
keep = [i for i, p in enumerate(problems) if not p.mixed]
positions = np.array([problems[i].target.pos for i in keep])
edges = np.quantile(positions, np.linspace(0, 1, BALANCE_SLICES + 1)[1:-1], axis=0)

held = {name: np.zeros(len(problems)) for name in NAMES}
with gzip.open(HERE / "heldout_voxel_random_s1.0.csv.gz", "rt", newline="") as f:
    for row in csv.DictReader(f):
        if row["controller"] in NAMES and row["condition"] == "nominal":
            held[row["controller"]][int(row["id"])] = row["held"] == "True"
held = np.array([held[name][keep] for name in NAMES])  # (controllers, problems)

rng = np.random.default_rng(0)
random_scores, even_scores = [], []
for _ in range(REPEATS):
    sets = np.array([rng.choice(len(keep), 40, replace=False) for _ in range(BALANCE_DRAWS)])
    best = min(sets, key=lambda ids: unevenness(positions[ids], edges))
    random_scores.append(100 * held[:, sets[0]].mean(axis=1))
    even_scores.append(100 * held[:, best].mean(axis=1))

print(f"held %: all 415 | plain random sets of 40: mean, spread (sd) | most even of {BALANCE_DRAWS}: "
      f"mean +/- standard error, spread")
rows = [(name, held[i].mean() * 100, np.array(random_scores)[:, i], np.array(even_scores)[:, i])
        for i, name in enumerate(NAMES)]
rows.append(("v36_sw - DLS", rows[3][1] - rows[0][1], rows[3][2] - rows[0][2], rows[3][3] - rows[0][3]))
for name, truth, plain, even in rows:
    print(f"{name:13s} {truth:5.1f} | {plain.mean():5.1f}, {plain.std():4.1f} | "
          f"{even.mean():5.1f} +/- {even.std() / REPEATS**0.5:.1f}, {even.std():4.1f}")
