"""Read every run's TensorBoard scalars once (read-only) and cache them in one pickle.

Usage: python dump_tb.py REPO_DIR OUT.pkl
"""

import glob
import pickle
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

repo, out = sys.argv[1], sys.argv[2]
data = {}

for run_dir in sorted(glob.glob(f"{repo}/runs/v*/")):
    name = run_dir.rstrip("/").split("/")[-1]
    series = {}

    for path in sorted(glob.glob(f"{run_dir}**/events.out.tfevents.*", recursive=True)):
        # Keep every scalar, and load almost no images (they are large and unused here).
        ea = EventAccumulator(path, size_guidance={"scalars": 0, "images": 1})
        ea.Reload()

        for tag in ea.Tags()["scalars"]:
            points = [(e.step, e.value, e.wall_time) for e in ea.Scalars(tag)]
            series.setdefault(tag, []).extend(points)

    data[name] = {tag: sorted(points) for tag, points in series.items()}
    print(name, len(series), flush=True)

with open(out, "wb") as f:
    pickle.dump(data, f)
