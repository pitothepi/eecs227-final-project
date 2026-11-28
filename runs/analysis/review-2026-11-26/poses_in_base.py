"""How often do sampled and benchmark poses overlap the base? Usage: poses_in_base.py REPO SCRATCH"""

import sys
from pathlib import Path

import numpy as np

repo, scratch = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(scratch))

from basecol import build_checker  # noqa: E402

from so101ik.benchmark import load_benchmark  # noqa: E402
from so101ik.kinematics import HOME_Q  # noqa: E402
from so101ik.sampling import sample_target, sample_valid_q  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

check = build_checker(repo, scratch / "model_basecol")
print("HOME pose:", check.contacts(HOME_Q))

sim = SimArm()
kin = sim.kin

# 1. Fresh uniform samples, as training and the benchmark draw them.
for margin in (0.9, 1.0):
    rng = np.random.default_rng(123)
    qs = np.array([sample_valid_q(sim, rng, margin) for _ in range(20000)])
    hits = np.array([check.contacts(q)["base"] for q in qs])
    xs = np.array([kin.task(q)[0] for q in qs])
    deep = hits > 0.005
    print(f"margin {margin}: {100 * np.mean(hits > 0):.1f}% of valid poses overlap the base "
          f"(>5 mm: {100 * deep.mean():.1f}%); behind (x<0): {100 * np.mean(hits[xs < 0] > 0):.1f}%, "
          f"front: {100 * np.mean(hits[xs >= 0] > 0):.1f}%")

# 2. The committed benchmark: replay its random stream (seed 0) to recover each goal pose.
problems = load_benchmark()
rng = np.random.default_rng(0)
goal_hit, start_hit = [], []

for p in problems:
    target, mixed, q_goal = sample_target(sim, rng)
    q_start = sample_valid_q(sim, rng)
    assert np.allclose(target.pos, p.target.pos) and np.allclose(q_start, p.q_start)
    goal_hit.append(check.contacts(q_goal)["base"])
    start_hit.append(check.contacts(q_start)["base"])

goal_hit, start_hit = np.array(goal_hit), np.array(start_hit)
x = np.array([p.target.pos[0] for p in problems])
mixed = np.array([p.mixed for p in problems])
behind = (x < 0) & ~mixed
print(f"benchmark goals overlapping the base: {np.sum(goal_hit > 0)}/500 "
      f"(>5 mm: {np.sum(goal_hit > 0.005)}); behind, non-mixed: "
      f"{np.sum(goal_hit[behind] > 0)}/{behind.sum()} (>5 mm: {np.sum(goal_hit[behind] > 0.005)})")
print(f"benchmark random starts overlapping the base: {np.sum(start_hit > 0)}/500")
np.save(scratch / "bench_goal_base_depth.npy", goal_hit)
