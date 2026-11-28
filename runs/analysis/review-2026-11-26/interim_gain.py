"""Near-target loop gain of several checkpoints per run (same measurement as loop_gain.py).

Usage: interim_gain.py REPO FILE [FILE ...]   (FILE = exported policy .npz, or "dls")

Prints, for each file, the median and 90th-percentile loop gain at 5 mm offsets: gripper metres
commanded this tick per metre of position error, in the worst direction.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo))

from so101ik.benchmark import load_benchmark  # noqa: E402
from so101ik.controllers import DLSController, PolicyController, within_tolerance  # noqa: E402
from so101ik.kinematics import HOME_Q, Kinematics  # noqa: E402
from so101ik.loop import run_loop  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

N_POSES, DELTA = 60, 0.005
kin, sim = Kinematics(), SimArm()
dls = DLSController(kin, "tuned")
poses = []

# On-target poses: where tuned DLS ends, for front targets it holds (as in loop_gain.py).
for p in load_benchmark():
    if p.mixed or p.target.pos[0] < 0:
        continue

    target = replace(p.target, speed=1.0)
    sim.reset(HOME_Q)
    rows = run_loop(sim, dls, lambda t: target, 240)

    if all(within_tolerance(r["err"], target) for r in rows[-30:]):
        poses.append((target, rows[-1]["q"]))

    if len(poses) == N_POSES:
        break


def worst_gain(ctrl, target: object, q: np.ndarray) -> float:
    """Largest eigenvalue magnitude of the 3 x 3 error-to-motion gain at one on-target pose."""
    x = kin.task(q)
    here = replace(target, pos=x[:3].copy(), pitch=float(x[3]), roll=float(x[4]))
    J = kin.jacobian(q)[:3]
    cols = []

    for k in range(3):
        d = np.zeros(3)
        d[k] = DELTA
        ctrl.reset()
        up = ctrl.step(q, q.copy(), replace(here, pos=here.pos + d))
        ctrl.reset()
        down = ctrl.step(q, q.copy(), replace(here, pos=here.pos - d))
        cols.append(J @ (up - down) / (2 * DELTA))

    return float(np.abs(np.linalg.eigvals(np.array(cols).T)).max())


for name in sys.argv[2:]:
    ctrl = dls if name == "dls" else PolicyController(kin, Path(name))
    gains = np.array([worst_gain(ctrl, t, q) for t, q in poses])
    print(f"{'/'.join(Path(name).parts[-3::2]):28s} median {np.median(gains):.2f}  "
          f"p90 {np.percentile(gains, 90):.2f}", flush=True)
