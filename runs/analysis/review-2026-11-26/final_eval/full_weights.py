"""What changes if every target asks for pitch and roll in full? The 415 unmixed problems, both ways.

The held-out sets draw each orientation weight from 0, 0.1 and 1 ("mix"). The pair evaluation asks
for the whole pose (both weights 1, "full"), because all its targets are reachable. This runs the
same problems (heldout_voxel without "mixed", random start, speed 1.0, fitted servo) with both, so
the pairs have a large sample to be compared with. Takes about 1 minute; output in full_weights.txt.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

import so101ik  # noqa: F401, E402
import numpy as np  # noqa: E402

from so101ik.actuator import FITTED_ACTUATOR  # noqa: E402
from so101ik.benchmark import EPISODE_TICKS, load_benchmark, score_episode  # noqa: E402
from so101ik.loop import run_loop  # noqa: E402
from so101ik.operator_session import CONTROLLERS, load_controllers  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

SPEED = 1.0


def run(job: tuple[str, str]) -> np.ndarray:
    """Run one controller on every problem: rows of (held, time to settle in s), shape (N, 2)."""
    name, mode = job
    controller = load_controllers([name])[name]
    arm = SimArm(actuator=FITTED_ACTUATOR)
    rows = []

    for i, problem in enumerate(load_benchmark(HERE.parent / "heldout_voxel.npz")):
        if problem.mixed:
            continue
        target = replace(problem.target, speed=SPEED)
        if mode == "full":
            target = replace(target, w_pitch=1.0, w_roll=1.0)

        arm.reset(problem.q_start)
        ticks = run_loop(arm, controller, lambda t: target, EPISODE_TICKS, lambda row: None)
        score = score_episode(ticks, problem.q_start, replace(problem, target=target), controller,
                              SPEED, i, "random")
        rows.append((score["held"], score["time_to_settle_s"]))

    return np.array(rows, dtype=float)


def main() -> None:
    jobs = [(name, mode) for mode in ("mix", "full") for name in CONTROLLERS]
    with ProcessPoolExecutor(10) as pool:
        results = dict(zip(jobs, pool.map(run, jobs)))

    rng = np.random.default_rng(0)
    for mode in ("mix", "full"):
        dls = results["fitted", mode]
        for name in CONTROLLERS:
            own = results[name, mode]
            gap = own[:, 0] - dls[:, 0]
            draws = 100 * gap[rng.integers(0, len(gap), (5000, len(gap)))].mean(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            both = (own[:, 0] > 0) & (dls[:, 0] > 0)
            print(f"{mode:4s} {name:7s} held {100 * own[:, 0].mean():5.1f}  vs DLS "
                  f"{100 * gap.mean():+5.1f} [{low:+.1f}, {high:+.1f}]  settle, s (DLS) "
                  f"{np.median(own[both, 1]):.2f} ({np.median(dls[both, 1]):.2f})  n={len(gap)}")


if __name__ == "__main__":
    main()
