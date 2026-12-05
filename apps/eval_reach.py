"""Run the reach benchmark for one controller at one or more speeds, and summarize.

Examples (from the repo root)::

    uv run python apps/eval_reach.py --controller tuned              # all 500, speeds 0.3 and 1.0
    uv run python apps/eval_reach.py --controller naive --viewer --ids 3 17 42 --speeds 1.0
    uv run python apps/eval_reach.py --controller policy --policy policies/v1.npz
    uv run python apps/eval_reach.py --controller fitted --benchmark voxel --starts home

Headless runs use several CPU cores and write ``results/reach_<controller>_<start>_s<speed>.csv``
(start = "random": the problem's own, sometimes awkward, start pose; "home": HOME_Q), or
``results/reach_voxel_...`` for ``--benchmark voxel`` (targets uniform over reachable space
instead of joint space; see ``so101ik/benchmark.py``). With
``--viewer`` the episodes play one by one in real time (space pauses, right arrow steps), the
arm teleports to each problem's start pose, and each result is printed as it finishes.

Read next: ``so101ik/benchmark.py`` (what an episode is and how it's scored).
"""

import os

# One math-library thread per process: we already run one process per core, and letting each
# process's numpy spawn a thread per core too makes them fight over the CPU (10x slower).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402  (imports after the env vars on purpose)
import csv  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path

import numpy as np  # noqa: E402

from so101ik.benchmark import (BENCHMARK_PATH, VOXEL_BENCHMARK_PATH,  # noqa: E402
                               load_benchmark, run_episode)
from so101ik.controllers import CONTROLLER_NAMES, make_controller  # noqa: E402
from so101ik.sim import SimArm  # noqa: E402

#: Gripper trail length shown in the viewer, ticks.
TRAIL_POINTS = 240

#: Default number of worker processes. Each holds its own MuJoCo copy (~430 MB measured). More =
#: faster until the cores run out; too many on a memory-limited WSL can trigger the OOM killer.
WORKERS = min(8, os.cpu_count() or 1)

#: The committed benchmarks, by how their targets were sampled.
BENCHMARKS = {
    "joint": BENCHMARK_PATH,
    "voxel": VOXEL_BENCHMARK_PATH,
}


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--controller", choices=CONTROLLER_NAMES, default="tuned")
    p.add_argument("--policy", type=Path, default=Path("policies/v1.npz"),
                   help="exported policy for --controller policy")

    p.add_argument("--speeds", type=float, nargs="+", default=[0.3, 1.0])
    p.add_argument("--starts", choices=["random", "home"], nargs="+", default=["random", "home"])
    p.add_argument("--ids", type=int, nargs="+", default=None, help="only these problem ids")
    p.add_argument("--benchmark", choices=list(BENCHMARKS), default="joint",
                   help="joint: the original set (front-heavy); voxel: uniform over reachable space")

    p.add_argument("--viewer", action="store_true", help="watch episodes in real time")
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--out-dir", type=Path, default=Path("results"))

    return p.parse_args()


# --- headless, parallel ------------------------------------------------------------------------
# Each worker process builds its own simulator and controller once, then runs many episodes.
_worker = {}


def _init_worker(controller_name: str, policy_path: Path | None, bench_path: Path) -> None:
    sim = SimArm()
    _worker["sim"] = sim
    _worker["controller"] = make_controller(controller_name, sim.kin, policy_path)
    _worker["problems"] = load_benchmark(bench_path)


def _run_one(job: tuple[int, float, str]) -> dict:
    problem_id, speed, start = job
    return run_episode(_worker["sim"], _worker["controller"], _worker["problems"][problem_id],
                       speed, problem_id, start)


def run_parallel(
    controller_name: str, policy_path: Path | None, ids: list[int], speed: float, start: str,
    workers: int, bench_path: Path,
) -> list[dict]:
    """Run the given problems at one speed and start kind across worker processes."""
    initargs = (controller_name, policy_path, bench_path)
    with Pool(workers, initializer=_init_worker, initargs=initargs) as pool:
        return pool.map(_run_one, [(i, speed, start) for i in ids], chunksize=4)


# --- with the viewer -----------------------------------------------------------------------------
def run_in_viewer(
    controller_name: str, policy_path: Path | None, ids: list[int], speed: float, start: str,
    bench_path: Path,
) -> list[dict]:
    """Run problems one at a time in the viewer, drawing the target and the gripper trail."""
    problems = load_benchmark(bench_path)
    sim = SimArm(viewer=True)
    controller = make_controller(controller_name, sim.kin, policy_path)
    results = []

    try:
        for problem_id in ids:
            trail = []

            def on_tick(row: dict) -> None:
                trail.append(row["x"][:3])
                del trail[:-TRAIL_POINTS]
                sim.set_target_marker(row["target"], trail=np.array(trail))

            row = run_episode(sim, controller, problems[problem_id], speed, problem_id, start,
                              on_tick)
            results.append(row)
            print(f"#{problem_id:3d} {row['preset']:8s} mixed={row['mixed']!s:5s} "
                  f"reached={row['reached']!s:5s} held={row['held']!s:5s} "
                  f"final {row['final_pos_mm']:6.1f} mm, pitch {row['final_pitch_deg']:5.1f} deg")
    finally:
        sim.close()

    return results


# --- reporting -----------------------------------------------------------------------------------
def write_csv(rows: list[dict], path: Path) -> None:
    """One line per episode."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    """Success rates and median errors, split by weighting and by mixed/unmixed targets."""
    print(f"{'group':22s} {'n':>4s} {'reached':>8s} {'held':>6s} {'pos mm':>7s} {'t_reach s':>9s} "
          f"{'flips/s':>7s}")
    groups = [("all", lambda r: True)]

    for preset in ("position", "partial", "full"):
        groups.append((f"{preset}, reachable", lambda r, p=preset: r["preset"] == p and not r["mixed"]))

    groups.append(("mixed (orientation on)", lambda r: r["mixed"] and r["preset"] != "position"))

    # Behind the base (target x < 0): where local IK can get trapped and the policy rarely
    # trains. Needs the target position, so only rows that carry it.
    groups.append(("behind base, reachable", lambda r: r.get("target_x", 0.0) < 0 and not r["mixed"]))

    for name, keep in groups:
        sel = [r for r in rows if keep(r)]

        if not sel:
            continue

        times = [r["time_to_reach_s"] for r in sel if r["reached"]]
        print(f"{name:22s} {len(sel):4d} {100 * np.mean([r['reached'] for r in sel]):7.1f}% "
              f"{100 * np.mean([r['held'] for r in sel]):5.1f}% "
              f"{np.median([r['final_pos_mm'] for r in sel]):7.1f} "
              f"{np.median(times) if times else float('nan'):9.2f} "
              f"{np.median([r['flips_per_s'] for r in sel]):7.2f}")


def main() -> None:
    args = parse_args()
    bench_path = BENCHMARKS[args.benchmark]
    ids = args.ids if args.ids is not None else list(range(len(load_benchmark(bench_path))))
    policy_path = args.policy if args.controller == "policy" else None
    label = f"policy-{args.policy.stem}" if policy_path else args.controller
    prefix = "reach" if args.benchmark == "joint" else "reach_voxel"

    for start in args.starts:
        for speed in args.speeds:
            print(f"\n== {label}, {args.benchmark} benchmark, {start} start, speed {speed}, "
                  f"{len(ids)} problems")

            if args.viewer:
                rows = run_in_viewer(args.controller, policy_path, ids, speed, start, bench_path)
            else:
                rows = run_parallel(args.controller, policy_path, ids, speed, start, args.workers,
                                    bench_path)
                write_csv(rows, args.out_dir / f"{prefix}_{label}_{start}_s{speed}.csv")

            print_summary(rows)


if __name__ == "__main__":
    main()
