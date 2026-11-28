"""RMS tracking error (mm) on three shapes, with and without one tick of command delay.

Usage: trace_check.py REPO SCRATCH [SPEED]
Same shapes and approach phase as the in-training eval (8 s per lap, 3 s approach, 3 laps).
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
speed = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
sys.path.insert(0, str(repo))

from so101ik.controllers import DLSController, PolicyController, apply_dq  # noqa: E402
from so101ik.kinematics import HOME_Q, Kinematics  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402
from so101ik.trajectories import (DEFAULT_CENTER, DEFAULT_SIZE, SCENARIOS, circle,  # noqa: E402
                                  square)

kin, sim = Kinematics(), SimArm()
oh = SCENARIOS["overhead"]
SHAPES = {
    "square level": square(np.array(DEFAULT_CENTER), DEFAULT_SIZE, 8.0, level=True, speed=speed),
    "circle": circle(np.array(DEFAULT_CENTER), DEFAULT_SIZE / 2, 8.0, speed=speed),
    "overhead": circle(np.array(oh["center"]), oh["size"] / 2, 8.0, speed=speed),
}
CTRLS = {
    "dls": DLSController(kin, "tuned"),
    "v24": PolicyController(kin, repo / "policies/v24.npz"),
    "v24 avg20": PolicyController(kin, scratch / "ckpts/v24_avg20.npz"),
    "v22_const": PolicyController(kin, repo / "policies/v22_const.npz"),
    "v22_const avg10": PolicyController(kin, scratch / "ckpts/v22_const_avg10.npz"),
}


def rms(ctrl, shape, delay):
    sim.reset(HOME_Q)
    ctrl.reset()
    q_cmd = sim.read_q()
    queue = deque([q_cmd.copy()] * delay)
    errors = []

    for tick in range(90 + 720):  # 3 s approach to the start point, then 3 laps
        t = max(tick - 90, 0) / 30
        target = shape(t)
        q_cmd = apply_dq(q_cmd, ctrl.step(sim.read_q(), q_cmd, target), kin)
        queue.append(q_cmd.copy())
        sim.write_q_cmd(queue.popleft())

        if tick >= 90:
            errors.append(np.linalg.norm(kin.pose_error(sim.read_q(), target)[:3]))

    return 1000 * np.sqrt(np.mean(np.square(errors)))


print(f"speed {speed}; RMS mm, nominal / 1-tick delay")
print(f"{'':16s}" + "".join(f"{n:>20s}" for n in SHAPES))

for name, ctrl in CTRLS.items():
    cells = [f"{rms(ctrl, s, 0):7.1f} /{rms(ctrl, s, 1):7.1f}" for s in SHAPES.values()]
    print(f"{name:16s}" + "".join(f"{c:>20s}" for c in cells), flush=True)
