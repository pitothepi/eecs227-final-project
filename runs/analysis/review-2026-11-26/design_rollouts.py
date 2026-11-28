"""Per-episode outcomes and per-tick reward terms, for judging the policy design.

Usage: design_rollouts.py REPO REVIEW_DIR [--workers N]   (held-out problems, home, full speed)

Writes res/design_episodes.csv (one row per episode: final errors, weights, joint-limit use,
the DLS least-squares cost and the training reward at the final pose) and res/design_reward.csv
(mean magnitude of each reward term, by distance to the target, for the policies).
"""

import csv
import os
import sys
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402

repo, review = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
sys.path.insert(0, str(repo))

from so101ik.benchmark import EPISODE_TICKS, HOLD_TICKS, load_benchmark  # noqa: E402
from so101ik.controllers import (ANGLE_SCALE, DLSController, PolicyController,  # noqa: E402
                                 apply_dq, within_tolerance)
from so101ik.env import REWARDS, reward  # noqa: E402
from so101ik.kinematics import HOME_Q  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

CONTROLLERS = {
    "dls": None,
    "v24 avg20": review / "ckpts" / "v24_avg20.npz",
    "v22_const avg10": review / "ckpts" / "v22_const_avg10.npz",
    "v24 final": repo / "policies" / "v24.npz",
}
WEIGHTS = REWARDS["v3_smooth"]
BANDS = (("far >10cm", 0.10, np.inf), ("1-10cm", 0.01, 0.10), ("<1cm", 0.0, 0.01))
W = {}


def init_worker():
    W["sim"] = SimArm()
    W["problems"] = load_benchmark(review / "heldout_v2.npz")
    W["ctrl"] = {}


def reward_terms(err, target, a, prev, raw) -> dict:
    """The parts of the v3_smooth reward at one tick (they sum to env.reward)."""
    d = float(np.linalg.norm(err[:3]))
    ang, w = np.abs(err[3:]), np.array([target.w_pitch, target.w_roll])
    terms = {
        "coarse_pos": -d / WEIGHTS.pos_scale,
        "coarse_ang": -ANGLE_SCALE / WEIGHTS.pos_scale * float(w @ ang),
        "fine_pos": 1 - np.tanh(d / WEIGHTS.fine_pos_scale),
        "fine_ang": float(w @ (1 - np.tanh(ang / WEIGHTS.fine_angle_scale))),
        "mid_pos": 1 - np.tanh(d / WEIGHTS.mid_pos_scale),
        "mid_ang": float(w @ (1 - np.tanh(ang / WEIGHTS.mid_angle_scale))),
        "effort": -WEIGHTS.action_cost * float(np.sum(raw**2)),
        "rate": -WEIGHTS.action_rate_cost * float(np.sum((a - prev) ** 2))
        * (1 - np.tanh(d / WEIGHTS.mid_pos_scale)),
    }
    assert np.isclose(sum(terms.values()), reward(err, target, a, prev, WEIGHTS, raw))

    return terms


def episode(job):
    name, pid = job
    sim = W["sim"]
    kin = sim.kin

    if name not in W["ctrl"]:
        path = CONTROLLERS[name]
        W["ctrl"][name] = DLSController(kin, "tuned") if path is None else PolicyController(kin, path)

    ctrl = W["ctrl"][name]
    problem = W["problems"][pid]
    target = replace(problem.target, speed=1.0)
    sim.reset(HOME_Q)
    ctrl.reset()
    q_cmd = sim.read_q()
    errs, at_limit, terms = [], [], {b[0]: [] for b in BANDS}

    for _ in range(EPISODE_TICKS):
        q = sim.read_q()
        prev = np.array(getattr(ctrl, "prev_action", np.zeros(5)), copy=True)
        dq = ctrl.step(q, q_cmd, target)
        q_cmd = apply_dq(q_cmd, dq, kin)
        sim.write_q_cmd(q_cmd)
        err = kin.pose_error(sim.read_q(), target)
        errs.append(err)
        at_limit.append(np.any(q_cmd - kin.q_lo < 0.005) or np.any(kin.q_hi - q_cmd < 0.005))

        if isinstance(ctrl, PolicyController):
            mean = ctrl.network_mean(ctrl.last_obs)
            zero = ctrl.last_obs.copy()
            zero[ctrl.error_idx] = 0.0
            raw = np.clip(mean - ctrl.network_mean(zero), -ctrl.raw_bound, ctrl.raw_bound)
            d = np.linalg.norm(err[:3])
            band = next(b for b, lo, hi in BANDS if lo <= d < hi)
            terms[band].append(reward_terms(err, target, ctrl.prev_action, prev, raw))

    err = np.array(errs)
    ok = np.array([within_tolerance(e, target) for e in err])
    last = np.abs(err[-HOLD_TICKS:]).mean(axis=0)
    final = err[-1]
    pos = np.linalg.norm(final[:3])
    ls_cost = pos**2 + (ANGLE_SCALE * target.w_pitch * final[3]) ** 2 + (ANGLE_SCALE * target.w_roll * final[4]) ** 2
    zero_action = np.zeros(5)
    row = {
        "controller": name,
        "id": pid,
        "mixed": problem.mixed,
        "w_pitch": target.w_pitch,
        "w_roll": target.w_roll,
        "target_x": float(target.pos[0]),
        "held": bool(ok[-HOLD_TICKS:].all()),
        "reached": bool(ok.any()),
        "final_pos_mm": float(1000 * np.linalg.norm(err[-HOLD_TICKS:, :3], axis=1).mean()),
        "final_pitch_deg": float(np.degrees(last[3])),
        "final_roll_deg": float(np.degrees(last[4])),
        "limit_ticks": int(np.sum(at_limit)),
        "limit_at_end": bool(np.all(at_limit[-HOLD_TICKS:])),
        "ls_cost_mm": float(1000 * np.sqrt(ls_cost)),
        "reward_at_end": float(reward(final, target, zero_action, zero_action, WEIGHTS, zero_action)),
    }
    summed = {b: ({k: float(np.sum([t[k] for t in v])) for k in v[0]}, len(v)) for b, v in terms.items() if v}

    return row, name, summed


def main():
    jobs = [(n, i) for n in CONTROLLERS for i in range(500)]

    with get_context("fork").Pool(workers, initializer=init_worker) as pool:
        results = pool.map(episode, jobs, chunksize=4)

    (review / "res").mkdir(exist_ok=True)

    with open(review / "res" / "design_episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0][0]))
        writer.writeheader()
        writer.writerows(r[0] for r in results)

    totals = {}

    for _, name, summed in results:
        for band, (sums, n) in summed.items():
            entry = totals.setdefault((name, band), [0, {}])
            entry[0] += n

            for k, v in sums.items():
                entry[1][k] = entry[1].get(k, 0.0) + v

    with open(review / "res" / "design_reward.csv", "w", newline="") as f:
        keys = ["controller", "band", "ticks"] + list(next(iter(totals.values()))[1])
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()

        for (name, band), (n, sums) in totals.items():
            writer.writerow({"controller": name, "band": band, "ticks": n,
                             **{k: v / n for k, v in sums.items()}})

    print("done")


if __name__ == "__main__":
    main()
