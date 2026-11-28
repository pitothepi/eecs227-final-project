"""Does the wrapped angle error point the wrong way for some targets? Usage: wrap_trap.py REPO SCRATCH

Pitch is -(lift + elbow + wrist_flex) + c and roll is -wrist_roll + c (kinematics.py), and the
joint ranges span more than 180 degrees either side. kinematics.pose_error wraps the difference to
(-180, 180]. When the *joint-space* change needed to reach the goal pose is more than 180 degrees,
following that error drives toward a joint limit ("wrap trap").
"""

import csv
import sys
from pathlib import Path

import numpy as np

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))

from so101ik.benchmark import load_benchmark  # noqa: E402
from so101ik.kinematics import HOME_Q, Kinematics, wrap  # noqa: E402
from so101ik.sampling import sample_target, sample_valid_q  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

kin = Kinematics()
print("joint ranges (deg):", np.round(np.degrees(kin.q_lo)), np.round(np.degrees(kin.q_hi)))

# 1. Check the claimed relations, pitch = -(q1+q2+q3) + c and roll = -q4 + c, numerically.
rng = np.random.default_rng(0)
cp, cr = [], []

for _ in range(2000):
    q = rng.uniform(kin.q_lo, kin.q_hi)
    x = kin.task(q)
    cp.append(wrap(x[3] + q[1] + q[2] + q[3]))
    cr.append(wrap(x[4] + q[4]))

cp, cr = np.array(cp), np.array(cr)
c_pitch, c_roll = np.angle(np.mean(np.exp(1j * cp))), np.angle(np.mean(np.exp(1j * cr)))
print(f"pitch const {np.degrees(c_pitch):.2f} deg (spread {np.degrees(np.abs(wrap(cp - c_pitch))).max():.2f}), "
      f"roll const {np.degrees(c_roll):.2f} deg (spread {np.degrees(np.abs(wrap(cr - c_roll))).max():.2f})")


# 2. Replay the committed benchmark (seed 0) and the held-out set to recover goal poses.
def traps(path, seed):
    problems = load_benchmark(path) if path else load_benchmark()
    sim = SimArm()
    gen = np.random.default_rng(seed)
    out = []

    for p in problems:
        # make_benchmark's order: target (goal pose, maybe a second pose for mixed), then start.
        state = gen.bit_generator.state
        target, mixed, q_goal = sample_target(sim, gen)
        q_start = sample_valid_q(sim, gen)
        assert np.allclose(target.pos, p.target.pos)

        # For mixed targets the orientation came from another pose: recover it by replaying.
        if mixed:
            replay = np.random.default_rng()
            replay.bit_generator.state = state
            sample_valid_q(sim, replay)
            replay.random()
            q_ori = sample_valid_q(sim, replay)
        else:
            q_ori = q_goal

        row = {"id": len(out), "mixed": mixed}

        for start_name, q0 in (("home", HOME_Q), ("random", q_start)):
            roll_need = abs(q_ori[4] - q0[4])
            pitch_need = abs((q_ori[1:4].sum()) - (q0[1:4].sum()))
            row[f"roll_trap_{start_name}"] = bool(p.target.w_roll >= 0.5 and roll_need > np.pi)
            row[f"pitch_trap_{start_name}"] = bool(p.target.w_pitch >= 0.5 and pitch_need > np.pi)

        out.append(row)

    return out


for name, path, seed in (("committed", None, 0), ("heldout", scratch / "heldout_v2.npz", 20261126)):
    rows = traps(path, seed)

    for start in ("home", "random"):
        r = sum(x[f"roll_trap_{start}"] for x in rows)
        pi = sum(x[f"pitch_trap_{start}"] for x in rows)
        print(f"{name} {start}: roll traps {r}/500, pitch traps {pi}/500")

    with open(scratch / f"res/traps_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

# 3. How often in training? Random start and goal over the full joint range (margin 1.0).
q4 = np.random.default_rng(1).uniform(kin.q_lo[4], kin.q_hi[4], size=(2, 200000))
frac = np.mean(np.abs(q4[0] - q4[1]) > np.pi)
print(f"training (uniform wrist-roll start and goal): {100 * frac:.1f}% of reaches have a roll trap "
      f"before weighting; x 0.7 weighted -> {70 * frac:.1f}%")
