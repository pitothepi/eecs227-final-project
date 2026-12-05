"""What do v28/v29/v30's flips look like while holding? Fitted servo, 50 eval problems, home start.

Usage (repo root): uv run python <this> POLICY.npz [POLICY.npz ...]
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from so101ik.actuator import FITTED_ACTUATOR
from so101ik.benchmark import HOLD_TICKS, START_POSES, load_benchmark
from so101ik.controllers import PolicyController, within_tolerance
from so101ik.loop import run_loop
from so101ik.sim import SimArm

TICK = 2 * np.pi / 4096           # one encoder tick, rad
DEADBANDS = {"1e-5": 1e-5, "0.1tk": 0.1 * TICK, "0.5tk": 0.5 * TICK, "1tk": TICK}


def flips(q_cmd, deadband):
    steps = np.diff(q_cmd, axis=0)
    d = np.sign(steps) * (np.abs(steps) > deadband)
    f = (d[1:] != 0) & (d[:-1] != 0) & (d[1:] != d[:-1])
    return f.sum(axis=0).mean() / (len(steps) / 30)


sim = SimArm(actuator=FITTED_ACTUATOR)
problems = load_benchmark()[:50]
for path in sys.argv[1:]:
    pol = PolicyController(sim.kin, Path(path))
    out = {k: [] for k in ["reached", "held", "frac_in", "err_mm", "err_p2p_mm", "q_p2p_tk",
                           "step_tk"] + list(DEADBANDS)}
    for p in problems:
        target = replace(p.target, speed=1.0)
        sim.reset(START_POSES["home"](p))
        rows = run_loop(sim, pol, lambda t: target, 450)
        err = np.array([r["err"] for r in rows])
        ok = np.array([within_tolerance(e, target) for e in err])
        qc = np.array([r["q_cmd"] for r in rows])[-(HOLD_TICKS + 1):]
        q = np.array([r["q"] for r in rows])[-HOLD_TICKS:]
        pe = 1000 * np.linalg.norm(err[-HOLD_TICKS:, :3], axis=1)
        out["reached"].append(ok.any())
        out["held"].append(ok[-HOLD_TICKS:].all())
        out["frac_in"].append(ok[-HOLD_TICKS:].mean())
        out["err_mm"].append(pe.mean())
        out["err_p2p_mm"].append(pe.max() - pe.min())
        out["q_p2p_tk"].append((q.max(0) - q.min(0)).max() / TICK)
        out["step_tk"].append(np.median(np.abs(np.diff(qc, axis=0))) / TICK)
        for k, v in DEADBANDS.items():
            out[k].append(flips(qc, v))
    a = {k: np.array(v, dtype=float) for k, v in out.items()}
    rn = a["reached"].astype(bool) & ~a["held"].astype(bool)
    print(f"\n{path}: reached {a['reached'].mean():.0%} held {a['held'].mean():.0%} "
          f"(reached-not-held {rn.sum()})")
    print("  median over problems: " + "  ".join(
        f"{k} {np.median(a[k]):.2f}" for k in ["err_mm", "err_p2p_mm", "q_p2p_tk", "step_tk"]))
    print("  flips/s by deadband:  " + "  ".join(f"{k} {np.median(a[k]):.1f}" for k in DEADBANDS))
    if rn.any():
        print("  reached-not-held: " + "  ".join(
            f"{k} {np.median(a[k][rn]):.2f}" for k in ["frac_in", "err_mm", "err_p2p_mm", "q_p2p_tk"]))
