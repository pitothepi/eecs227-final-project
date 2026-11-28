"""Does each controller treat rotated copies of the same problem the same way?

Usage: pan_symmetry.py REPO REVIEW_DIR [--workers N]

Turning the whole problem (start pose and target) about the base's pan axis is an exact symmetry
of the arm: pan joint + delta, target position rotated about the axis by -delta, pitch and roll
unchanged (the pan axis is vertical, at x = 0.039 m, pointing down; checked numerically). The
floor is symmetric too; only the pan joint limit breaks it. So a controller that has "got" the
geometry behaves identically on every copy. Home starts, held-out problems; a rotation is only
used when the goal pose stays inside 90% of the pan range.
"""

import os
import sys
from multiprocessing import get_context
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402

repo, review = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
sys.path.insert(0, str(repo))

from so101ik.benchmark import Problem, load_benchmark, run_episode  # noqa: E402
from so101ik.controllers import DLSController, PolicyController  # noqa: E402
from so101ik.kinematics import HOME_Q, Kinematics, Target  # noqa: E402
from so101ik.sampling import sample_target, sample_valid_q  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

DELTAS = np.radians([0.0, -45.0, -22.5, 22.5, 45.0])
SEED = 20261126
AXIS = Kinematics()._forward(HOME_Q)[1][0]  # a point on the pan axis

CONTROLLERS = {
    "dls": None,
    "v24 avg20": review / "ckpts" / "v24_avg20.npz",
    "v22_const avg10": review / "ckpts" / "v22_const_avg10.npz",
    "v24 final": repo / "policies" / "v24.npz",
}


def rotate_target(t: Target, delta: float) -> Target:
    """The target of the problem turned by +delta of pan (rotation by -delta about the axis)."""
    c, s = np.cos(-delta), np.sin(-delta)
    rel = t.pos - AXIS
    pos = AXIS + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]])

    return Target(pos=pos, pitch=t.pitch, roll=t.roll, w_pitch=t.w_pitch, w_roll=t.w_roll)


def goal_pans() -> np.ndarray:
    """Pan angle of each held-out goal pose (replaying make_benchmark's random stream)."""
    problems = load_benchmark(review / "heldout_v2.npz")
    sim, rng, pans = SimArm(), np.random.default_rng(SEED), []

    for p in problems:
        target, _, q_goal = sample_target(sim, rng)
        sample_valid_q(sim, rng)
        assert np.allclose(target.pos, p.target.pos)
        pans.append(q_goal[0])

    return np.array(pans)


W = {}


def init_worker():
    W["sim"] = SimArm()
    W["problems"] = load_benchmark(review / "heldout_v2.npz")
    W["ctrl"] = {}


def episode(job):
    name, pid, delta = job
    sim = W["sim"]

    if name not in W["ctrl"]:
        path = CONTROLLERS[name]
        W["ctrl"][name] = DLSController(sim.kin, "tuned") if path is None else PolicyController(sim.kin, path)

    p = W["problems"][pid]
    q0 = HOME_Q.copy()
    q0[0] += delta
    turned = Problem(q_start=q0, target=rotate_target(p.target, delta), mixed=p.mixed)
    row = run_episode(sim, W["ctrl"][name], turned, 1.0, pid, "random")

    return name, pid, delta, row["held"], row["final_pos_mm"]


def action_difference(name: str, ids: list[int]) -> dict:
    """Median relative change of dq when the same state is turned (0 = perfectly symmetric),
    split by distance to the target."""
    sim = SimArm()
    kin = sim.kin
    path = CONTROLLERS[name]
    ctrl = DLSController(kin, "tuned") if path is None else PolicyController(kin, path)
    problems = load_benchmark(review / "heldout_v2.npz")
    rng = np.random.default_rng(1)
    diffs = []

    for pid in ids:
        target = problems[pid].target
        sim.reset(HOME_Q)
        ctrl.reset()
        q_cmd = sim.read_q()

        for tick in range(60):
            q = sim.read_q()
            prev = getattr(ctrl, "prev_action", None)
            prev = None if prev is None else prev.copy()
            dq = ctrl.step(q, q_cmd, target)

            if tick % 6 == 0 and np.linalg.norm(dq) > 1e-4:
                delta = float(rng.choice(DELTAS[1:]))
                turn = np.array([delta, 0, 0, 0, 0])
                saved = getattr(ctrl, "prev_action", None)
                saved = None if saved is None else saved.copy()

                if prev is not None:
                    ctrl.prev_action = prev

                dq_turned = ctrl.step(q + turn, q_cmd + turn, rotate_target(target, delta))

                if saved is not None:
                    ctrl.prev_action = saved

                distance = np.linalg.norm(kin.pose_error(q, target)[:3])
                diffs.append((distance, np.linalg.norm(dq_turned - dq) / np.linalg.norm(dq)))

            q_cmd = np.clip(q_cmd + dq, kin.q_lo, kin.q_hi)
            sim.write_q_cmd(q_cmd)

    d = np.array(diffs)
    bands = {"all": d[:, 0] >= 0, "far >10cm": d[:, 0] > 0.1, "1-10cm": (d[:, 0] <= 0.1) & (d[:, 0] > 0.01),
             "<1cm": d[:, 0] <= 0.01}

    return {k: (float(np.median(d[m, 1])), int(m.sum())) for k, m in bands.items() if m.any()}


def main():
    if "--actions-only" in sys.argv:
        pans = goal_pans()
        ids = [i for i in range(500) if np.any(np.abs(pans[i] + DELTAS[1:]) <= 0.9 * Kinematics().q_hi[0])]

        for n in CONTROLLERS:
            change = action_difference(n, ids[:100])
            print(f"{n:18s} " + ", ".join(f"{k} {100 * v:.1f}% (n={c})" for k, (v, c) in change.items()))

        return

    pans = goal_pans()
    limit = 0.9 * Kinematics().q_hi[0]
    ok = np.array([np.abs(pans + d) <= limit for d in DELTAS[1:]]).T  # (500, 4)
    jobs = [(n, i, 0.0) for n in CONTROLLERS for i in range(500)]
    jobs += [(n, i, float(d)) for n in CONTROLLERS for i in range(500)
             for k, d in enumerate(DELTAS[1:]) if ok[i, k]]

    with get_context("fork").Pool(workers, initializer=init_worker) as pool:
        results = pool.map(episode, jobs, chunksize=4)

    held = {(n, i, d): h for n, i, d, h, _ in results}
    print(f"{len(jobs) // len(CONTROLLERS) - 500} rotated copies per controller")
    print(f"{'controller':18s} held original  held turned  outcome differs  dq change (median)")

    for n in CONTROLLERS:
        turned = [(i, d) for (m, i, d) in held if m == n and d != 0.0]
        same_ids = sorted({i for i, _ in turned})
        base = np.mean([held[(n, i, 0.0)] for i, _ in turned])
        rot = np.mean([held[(n, i, d)] for i, d in turned])
        differs = np.mean([held[(n, i, d)] != held[(n, i, 0.0)] for i, d in turned])
        change = action_difference(n, same_ids[:100])
        split = ", ".join(f"{k} {100 * v:.1f}% (n={c})" for k, (v, c) in change.items())
        print(f"{n:18s} {100 * base:12.1f} {100 * rot:12.1f} {100 * differs:15.1f}%   dq change: {split}")


if __name__ == "__main__":
    main()
