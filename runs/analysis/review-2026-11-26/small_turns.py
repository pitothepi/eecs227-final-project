"""Pan-symmetry check for small turns (+-10 deg) on states well away from the pan limits.

Usage: small_turns.py REPO REVIEW_DIR

The same comparison as pan_symmetry.action_difference, restricted to states with |pan| < 35 deg,
so a policy that treats the joint limits differently has no reason to change its step.
"""

import sys
from pathlib import Path

import numpy as np

repo, review = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(review))

import pan_symmetry as ps  # noqa: E402  (reads REPO and REVIEW_DIR from sys.argv)
from so101ik.benchmark import load_benchmark  # noqa: E402
from so101ik.controllers import DLSController, PolicyController  # noqa: E402
from so101ik.kinematics import HOME_Q  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

problems = load_benchmark(review / "heldout_v2.npz")
sim = SimArm()
kin = sim.kin
rng = np.random.default_rng(2)

for name, path in ps.CONTROLLERS.items():
    ctrl = DLSController(kin, "tuned") if path is None else PolicyController(kin, path)
    changes = []

    for pid in range(300):
        target = problems[pid].target
        sim.reset(HOME_Q)
        ctrl.reset()
        q_cmd = sim.read_q()

        for tick in range(60):
            q = sim.read_q()
            prev = getattr(ctrl, "prev_action", np.zeros(5)).copy()
            dq = ctrl.step(q, q_cmd, target)
            delta = np.radians(10.0) * rng.choice([-1.0, 1.0])

            if tick % 6 == 0 and np.linalg.norm(dq) > 1e-4 and abs(q[0]) < np.radians(35):
                after = ctrl.prev_action.copy() if path is not None else None

                if path is not None:
                    ctrl.prev_action = prev

                turn = np.array([delta, 0, 0, 0, 0])
                turned = ctrl.step(q + turn, q_cmd + turn, ps.rotate_target(target, delta))

                if path is not None:
                    ctrl.prev_action = after

                changes.append(np.linalg.norm(turned - dq) / np.linalg.norm(dq))

            q_cmd = np.clip(q_cmd + dq, kin.q_lo, kin.q_hi)
            sim.write_q_cmd(q_cmd)

    print(f"{name:18s} 10 deg turns: median change of dq {100 * np.median(changes):.1f}% (n={len(changes)})")
