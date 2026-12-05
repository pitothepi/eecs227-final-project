"""Print a run's eval + training curves per 10M bin. Usage: curve.py RUN [RUN ...]"""
import glob
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ["eval/held_pct", "eval/reached_pct", "eval/flips_per_s", "eval/median_final_mm",
        "env/success_rate", "env/action_change", "train/std", "rollout/ep_rew_mean",
        "train/approx_kl", "train/clip_fraction", "train/grad_steps"]
BIN = 10e6

for run in sys.argv[1:]:
    data = {}
    for f in sorted(glob.glob(f"runs/{run}/**/events.out.tfevents.*", recursive=True)):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for t in TAGS:
            if t in ea.Tags()["scalars"]:
                data.setdefault(t, []).extend((e.step, e.value) for e in ea.Scalars(t))
    print(f"\n{run}   bin(M)  " + "  ".join(t.split("/")[1][:10] for t in TAGS))
    for lo in np.arange(0, 320e6, BIN):
        vals = []
        for t in TAGS:
            sel = [v for s, v in data.get(t, []) if lo < s <= lo + BIN]
            vals.append(f"{np.mean(sel):10.4g}" if sel else f"{'-':>10s}")
        print(f"{run} {lo / 1e6:5.0f}-{(lo + BIN) / 1e6:3.0f}  " + "  ".join(vals))
