"""Average the actor weights (and input statistics) of a run's last K checkpoints.

Checkpoints are sorted by step number (their names are zero-padded to 9 digits, so sorting by
name gives the same order until a run passes 1 billion steps).

Usage: avg_ckpts.py RUN_DIR K OUT.npz   (e.g. runs/v22_const 10 ckpts/v22_const_avg10.npz)
"""
import sys
from pathlib import Path

import numpy as np

files = sorted(Path(sys.argv[1], "checkpoints").glob("*.npz"), key=lambda f: int(f.stem))[-int(sys.argv[2]):]
data = [np.load(f) for f in files]
out = {key: data[-1][key] for key in data[-1].files}

for key in ("W0", "b0", "W1", "b1", "W2", "b2", "obs_mean", "obs_var"):
    out[key] = np.mean([d[key] for d in data], axis=0)

np.savez(sys.argv[3], **out)
print(f"averaged {len(files)} checkpoints: {files[0].stem} .. {files[-1].stem} -> {sys.argv[3]}")
