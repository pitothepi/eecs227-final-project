"""Near-target loop gain: gripper metres moved this tick per metre of position error.

Usage: loop_gain.py REPO NAME [NAME ...]   (NAME = dls or a file stem in policies/)

For each of 60 held-by-DLS targets, put the arm on target (q*, from DLS), offset the target by
+/- delta along x, y, z, map each controller's single step through the Jacobian, and report the
largest eigenvalue of that 3 x 3 gain. An integrating loop with a delay of d ticks, per-tick gain
g and an ideal servo is only stable if g < 2 sin(pi / (2 (2d + 1))): 2, 1.0, 0.62, 0.45 for
d = 0, 1, 2, 3.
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

kin, sim = Kinematics(), SimArm()
dls = DLSController(kin, "tuned")
problems = load_benchmark()

# On-target poses: where tuned DLS ends, for front targets it holds.
poses = []

for i, p in enumerate(problems):
    if p.mixed or p.target.pos[0] < 0:
        continue

    target = replace(p.target, speed=1.0)
    sim.reset(HOME_Q)
    rows = run_loop(sim, dls, lambda t: target, 240)

    if all(within_tolerance(r["err"], target) for r in rows[-30:]):
        poses.append((target, rows[-1]["q"]))

    if len(poses) == 60:
        break


def gain(ctrl, target, q, delta):
    x = kin.task(q)
    here = replace(target, pos=x[:3].copy(), pitch=float(x[3]), roll=float(x[4]))
    J = kin.jacobian(q)[:3]
    cols = []

    for k in range(3):
        d = np.zeros(3)
        d[k] = delta
        ctrl.reset()
        up = ctrl.step(q, q.copy(), replace(here, pos=here.pos + d))
        ctrl.reset()
        down = ctrl.step(q, q.copy(), replace(here, pos=here.pos - d))
        cols.append(J @ (up - down) / (2 * delta))

    return np.array(cols).T


for name in sys.argv[2:]:
    ctrl = dls if name == "dls" else PolicyController(kin, repo / "policies" / f"{name}.npz")
    out = [f"{name:12s}"]

    for delta in (0.001, 0.005, 0.02):
        eig = np.array([np.linalg.eigvals(gain(ctrl, t, q, delta)) for t, q in poses])
        big = np.abs(eig).max(axis=1)
        out.append(f"delta {1000 * delta:4.0f} mm: max|eig| median {np.median(big):.2f} "
                   f"p90 {np.percentile(big, 90):.2f} (>1: {np.mean(big > 1) * 100:3.0f}%, "
                   f">0.62: {np.mean(big > 0.62) * 100:3.0f}%)")

    print("  |  ".join(out), flush=True)
