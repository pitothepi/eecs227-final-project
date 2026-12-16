"""The reach benchmark on the real arm: reach and hold a set of targets, scored like the sim's.

Examples (from the repo root)::

    uv run python apps/reach_real.py --port COM5 --controller tuned
    uv run python apps/reach_real.py --port COM5 --controller policy --policy policies/v24.npz
    uv run python apps/reach_real.py --arm sim --controller tuned      # same procedure, in the sim

Each problem: move back to HOME_Q (a slow straight line in joint space), settle, then run the
controller toward the problem's target for 8 s at ``--speed``. Scored exactly as
``apps/eval_reach.py`` scores the sim (``benchmark.score_episode``): reached = within 5 mm / 5 deg at
any tick, held = for the whole last second. The pose comes from the arm's own encoders through
the kinematics, not from an external measurement.

The problems are the first ``--n`` of the committed benchmark that lie in front of the arm, above
the base and aren't "mixed" (``benchmark.real_arm_ids``), so every controller and both arms face
the same ones. Ctrl-C stops after the current problem's move, parks the arm where it started and
turns torque off; the problems finished so far are still scored and saved.

Writes ``results/reach_<arm>-arm_<controller>_home_s<speed>.csv`` (one row per problem, the same
columns as eval_reach's).

For the report's numbers use ``apps/eval_pairs.py`` instead: from home to targets in front, as here,
nearly every controller succeeds in the sim, so this test can't tell them apart.

Read next: ``so101ik/benchmark.py`` (run_episode_from_home, score_episode).
"""

import argparse
import csv
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import RealArm
from so101ik.benchmark import load_benchmark, real_arm_ids, run_episode_from_home
from so101ik.controllers import CONTROLLER_NAMES, make_controller
from so101ik.kinematics import HOME_Q, Kinematics

#: Problems per run by default. 20 takes about 4 minutes per controller (11 s each).
N_PROBLEMS = 20

#: Target speed by default: the real arm's usual 0.3 (fraction of the max joint speed).
SPEED = 0.3


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", choices=["sim", "real"], default="real")
    p.add_argument("--port", default=None, help='real arm serial port, e.g. "COM5" or "/dev/ttyACM0"')
    p.add_argument("--controller", choices=CONTROLLER_NAMES, default="tuned")
    p.add_argument("--policy", type=Path, default=Path("policies/v24.npz"),
                   help="exported policy for --controller policy")
    p.add_argument("--n", type=int, default=N_PROBLEMS, help="how many problems")
    p.add_argument("--ids", type=int, nargs="+", default=None,
                   help="exactly these problem ids instead (see benchmark.real_arm_ids)")
    p.add_argument("--speed", type=float, default=SPEED)
    p.add_argument("--yes", action="store_true", help="don't ask before moving the real arm")
    p.add_argument("--out", type=Path, default=None, help="CSV path (default: see above)")

    args = p.parse_args()
    if args.arm == "real" and args.port is None:
        p.error("--arm real needs --port")
    if not 0 < args.speed <= 1:
        p.error("--speed must be in (0, 1]")

    return args


def controller_label(args: argparse.Namespace) -> str:
    """Short name for output: "tuned", "naive", "fitted", or "policy-<file stem>"."""
    return f"policy-{args.policy.stem}" if args.controller == "policy" else args.controller


def make_arm(args: argparse.Namespace, n_problems: int):
    """The sim arm at HOME_Q, or the real arm enabled where it rests (after asking)."""
    if args.arm == "sim":
        from so101ik.sim import SimArm  # here, so the real-arm path never needs MuJoCo

        return SimArm(q0=HOME_Q)

    if not args.yes:
        input(f"The arm will move to the home pose, then reach for {n_problems} targets in front "
              f"of it with {controller_label(args)} (about {11 * n_problems // 60 + 1} min). "
              f"Clear the space around it, then press Enter (Ctrl-C to cancel). ")

    arm = RealArm(args.port)
    try:
        arm.enable()
    except Exception:
        arm.close()  # torque off again if enabling failed half-way
        raise

    return arm


def run_all(arm, controller, problems, ids: list[int], speed: float) -> list[dict]:
    """Run the problems in order, printing each result; stop early on Ctrl-C."""
    results = []
    q_cmd = arm.read_q()

    for problem_id in ids:
        # Ctrl-C during an episode is caught by run_loop (result None); during the move home
        # it arrives here. Either way: stop, keep what's finished.
        try:
            result, q_cmd = run_episode_from_home(arm, controller, problems[problem_id], speed,
                                                  problem_id, q_cmd)
        except KeyboardInterrupt:
            result = None

        if result is None:
            print("stopped: the unfinished problem isn't scored")
            break

        results.append(result)
        print(f"#{problem_id:3d} {result['preset']:8s} reached={result['reached']!s:5s} "
              f"held={result['held']!s:5s} final {result['final_pos_mm']:6.1f} mm, "
              f"pitch {result['final_pitch_deg']:5.1f} deg, flips {result['flips_per_s']:4.1f}/s")

    return results


def print_summary(results: list[dict], label: str) -> None:
    """Reached / held counts and median final error and jitter."""
    if not results:
        return

    reached = sum(r["reached"] for r in results)
    held = sum(r["held"] for r in results)
    final_mm = np.median([r["final_pos_mm"] for r in results])
    flips = np.median([r["flips_per_s"] for r in results])
    print(f"\n{label}: reached {reached}/{len(results)}, held {held}/{len(results)}, "
          f"median final error {final_mm:.1f} mm, median flips {flips:.1f}/s")


def write_csv(results: list[dict], path: Path) -> None:
    """One line per problem (the same columns as eval_reach's CSVs)."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    args = parse_args()
    problems = load_benchmark()
    ids = args.ids if args.ids is not None else real_arm_ids(problems, args.n)
    policy_path = args.policy if args.controller == "policy" else None
    controller = make_controller(args.controller, Kinematics(), policy_path)

    arm = make_arm(args, len(ids))
    try:
        results = run_all(arm, controller, problems, ids, args.speed)
    finally:
        arm.close()  # the real arm parks where it started, then torque goes off

    label = f"{args.arm} arm, {controller_label(args)}, speed {args.speed:g}"
    print_summary(results, label)
    if args.arm == "real":
        print(f"serial reads that failed twice (last reading reused): {arm.read_failures}")

    if results:
        name = f"reach_{args.arm}-arm_{controller_label(args)}_home_s{args.speed:g}.csv"
        path = args.out or Path("results") / name
        write_csv(results, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
