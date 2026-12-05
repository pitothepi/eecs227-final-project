"""Two checks on why v29/v30 shake while holding.

1. Probe: in settled holding states, move the target a few mm along x/y/z and ask the policy what
   it does. Report how far its one-tick step moves the hand toward the target (mm), vs the error.
   A linear controller gives a ramp; a relay (bang-bang) gives a step of fixed size near 0.
2. Servo sweep: the same 50 problems on servos with different delays. A relay/high-gain limit
   cycle grows with delay; a learned "wiggle" wouldn't care.

Usage (repo root): uv run python <this> POLICY.npz [POLICY.npz ...]
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR, Actuator
from so101ik.benchmark import HOLD_TICKS, START_POSES, load_benchmark
from so101ik.controllers import PolicyController, action_to_dq, within_tolerance
from so101ik.loop import run_loop
from so101ik.obs import policy_obs
from so101ik.sim import SimArm

TICK = 2 * np.pi / 4096
SHIFTS_MM = [-8, -5, -3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3, 5, 8]
SERVOS = {
    "ideal": IDEAL_ACTUATOR,
    "fit d=0": replace(FITTED_ACTUATOR, delay_s=0.0),
    "fit d=33ms": FITTED_ACTUATOR,
    "fit d=67ms": replace(FITTED_ACTUATOR, delay_s=2 / 30),
}
N = 50


def flips_1tick(qc):
    steps = np.diff(qc, axis=0)
    d = np.sign(steps) * (np.abs(steps) > TICK)
    f = (d[1:] != 0) & (d[:-1] != 0) & (d[1:] != d[:-1])
    return f.sum(axis=0).mean() / (len(steps) / 30)


def episode(sim, pol, p):
    target = replace(p.target, speed=1.0)
    sim.reset(START_POSES["home"](p))
    pol.reset()
    rows = run_loop(sim, pol, lambda t: target, 450)
    return target, rows


def probe(pol, sim, path):
    kin = sim.kin
    toward = {s: [] for s in SHIFTS_MM}
    for p in load_benchmark()[:N]:
        target, rows = episode(sim, pol, p)
        if not within_tolerance(rows[-1]["err"], target):
            continue
        q, q_cmd = rows[-1]["q"], rows[-1]["q_cmd"]
        prev_a, prev_q = pol.prev_action.copy(), pol.prev_q.copy()
        hand = kin.task(q)
        for axis in range(3):
            u = np.eye(3)[axis]
            for s in SHIFTS_MM:
                t = replace(target, pos=hand[:3] + u * s / 1000)
                obs = policy_obs(kin, q, q_cmd, t, prev_a, prev_q, pol.obs_layout)
                dq = action_to_dq(pol.act(obs), t, pol.action_mode)
                moved = (kin.task(q_cmd + dq)[:3] - kin.task(q_cmd)[:3]) @ u * 1000
                toward[s].append(moved * np.sign(s))
    print(f"\n{path}: hand step toward the target in one tick (mm), median [IQR] over states x axes")
    for s in SHIFTS_MM:
        v = np.array(toward[s])
        print(f"  error {s:+6.2f} mm: {np.median(v):+6.3f} [{np.percentile(v, 25):+.3f}, "
              f"{np.percentile(v, 75):+.3f}]   (n {len(v)})")


def sweep(pol, path):
    print(f"\n{path}: servo sweep, {N} problems")
    for name, act in SERVOS.items():
        sim = SimArm(actuator=act)
        held, reached, p2p, fl = [], [], [], []
        for p in load_benchmark()[:N]:
            target, rows = episode(sim, pol, p)
            ok = np.array([within_tolerance(r["err"], target) for r in rows])
            err = 1000 * np.linalg.norm(np.array([r["err"][:3] for r in rows[-HOLD_TICKS:]]), axis=1)
            qc = np.array([r["q_cmd"] for r in rows])[-(HOLD_TICKS + 1):]
            held.append(ok[-HOLD_TICKS:].all())
            reached.append(ok.any())
            if ok.any():
                p2p.append(err.max() - err.min())
                fl.append(flips_1tick(qc))
        print(f"  {name:11s} reached {np.mean(reached):4.0%} held {np.mean(held):4.0%}  "
              f"err p2p {np.median(p2p):5.2f} mm  flips(1 tick) {np.median(fl):5.1f}/s")


for path in sys.argv[1:]:
    sim = SimArm(actuator=FITTED_ACTUATOR)
    pol = PolicyController(sim.kin, Path(path))
    probe(pol, sim, path)
    sweep(pol, path)
