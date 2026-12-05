"""Is the holding shake a period-2 oscillation the policy makes by itself via its prev_action input?

For settled episodes (fitted servo, 50 eval problems, home start):
  * lag-1 autocorrelation of each joint's command step over the last second (-1 = flips every
    tick, a period-2 cycle);
  * d(action)/d(prev_action), 5x5, by finite differences at the final state: its eigenvalues.
    A real eigenvalue near or below -1 means the policy alone (frozen arm) alternates;
  * the same frozen-arm loop run for 30 ticks: feed the policy its own action, keep q, q_cmd,
    target fixed. If it still flips, the oscillator lives in the network, not the arm.

Usage (repo root): uv run python <this> POLICY.npz [POLICY.npz ...]
Set SERVO=ideal to run the episodes on the ideal servo (for ideal-trained policies).
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR
from so101ik.benchmark import HOLD_TICKS, START_POSES, load_benchmark
from so101ik.controllers import PolicyController, within_tolerance
from so101ik.loop import run_loop
from so101ik.obs import policy_obs
from so101ik.sim import SimArm

H = 1e-3


def act_from(pol, kin, q, q_cmd, target, prev_a, prev_q):
    obs = policy_obs(kin, q, q_cmd, target, prev_a, prev_q, pol.obs_layout)
    return pol.act(obs)


SERVO = IDEAL_ACTUATOR if os.environ.get("SERVO") == "ideal" else FITTED_ACTUATOR

for path in sys.argv[1:]:
    sim = SimArm(actuator=SERVO)
    kin = sim.kin
    pol = PolicyController(kin, Path(path))
    ac1, eig_min, frozen_flips, frozen_amp, live_amp = [], [], [], [], []
    for p in load_benchmark()[:50]:
        target = replace(p.target, speed=1.0)
        sim.reset(START_POSES["home"](p))
        pol.reset()
        rows = run_loop(sim, pol, lambda t: target, 450)
        if not any(within_tolerance(r["err"], target) for r in rows[-HOLD_TICKS:]):
            continue
        qc = np.array([r["q_cmd"] for r in rows])[-(HOLD_TICKS + 1):]
        steps = np.diff(qc, axis=0)
        for j in range(5):
            s = steps[:, j]
            if s.std() > 1e-6:
                ac1.append(np.corrcoef(s[:-1], s[1:])[0, 1])
        live_amp.append(np.abs(steps).mean())

        # Jacobian of the action wrt prev_action at the final state.
        q, q_cmd = rows[-1]["q"], rows[-1]["q_cmd"]
        a0, pq = pol.prev_action.copy(), pol.prev_q.copy()
        base = act_from(pol, kin, q, q_cmd, target, a0, pq)
        J = np.zeros((5, 5))
        for k in range(5):
            da = np.zeros(5, dtype=np.float32)
            da[k] = H
            J[:, k] = (act_from(pol, kin, q, q_cmd, target, a0 + da, pq) - base) / H
        eig_min.append(np.linalg.eigvals(J).real.min())

        # Frozen arm: only prev_action evolves.
        a = a0
        seq = []
        for _ in range(30):
            a = act_from(pol, kin, q, q_cmd, target, a, q)
            seq.append(a)
        seq = np.array(seq)[10:]
        d = np.diff(seq, axis=0)
        frozen_flips.append(((d[1:] * d[:-1]) < -1e-8).mean())
        frozen_amp.append(np.abs(seq.max(0) - seq.min(0)).max())

    print(f"\n{path}: {len(live_amp)} settled episodes")
    print(f"  live: lag-1 autocorr of command steps, median {np.median(ac1):+.2f} "
          f"(share < -0.5: {np.mean(np.array(ac1) < -0.5):.0%})")
    print(f"  d(action)/d(prev_action): most negative eigenvalue median {np.median(eig_min):+.2f}, "
          f"share below -1: {np.mean(np.array(eig_min) < -1):.0%}")
    print(f"  frozen arm, action-only loop: share of steps that reverse {np.median(frozen_flips):.0%}, "
          f"action swing (max over joints) median {np.median(frozen_amp):.3f}")
