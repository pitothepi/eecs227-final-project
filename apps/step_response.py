"""Measure how fast each joint follows a command step, on the real arm or in the sim.

Examples (from the repo root)::

    uv run python apps/step_response.py --arm sim                       # the reference (WSL)
    uv run python apps/step_response.py --arm real --port COM5          # at the arm (Windows)
    uv run python apps/step_response.py --arm real --port COM5 --joints elbow_flex --hz 100
    uv run python apps/step_response.py --arm real --port COM5 --hz 100 --pose reach

What it does: moves the arm slowly (MOVE_S) to the test pose (``--pose``, default HOME_Q, the
pose training and the benchmark start from; see TEST_POSES). Then for each joint it jumps the command by +STEP, holds, jumps back, holds, a few
times. It logs every reading, and at the end parks the arm where it started and turns torque
off (also on Ctrl-C). Then it prints, per joint and direction (median over repeats), how
far along the joint is 1, 2 and 3 control ticks after the jump, and the time to 10 / 50 / 90%.

Why: the policies were trained on the sim's answer (about half of a 0.1 rad step done one tick
later), and lose much of their accuracy when the arm answers a tick later than that
(runs/analysis/review-2026-11-26/REVIEW.md). Compare the real arm's numbers with the sim's:
a "t50" one tick (33 ms) later than the sim's means about one tick of extra delay.

``--hz`` above 30 (real arm only) reads more often, so the times are finer than one tick;
the command still changes only at the jumps.

Writes one CSV row per reading to ``results/step_<arm>_<hz>hz[_<pose>].csv``.

Read next: ``so101ik/step_response.py`` (the plan, the loop and the numbers).
"""

import argparse
import csv
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import CONTROL_HZ, RealArm
from so101ik.kinematics import HOME_Q, JOINT_NAMES
from so101ik.step_response import TICKS_AFTER, run_plan, step_metrics, step_plan

#: Size of each command jump, radians (0.1 rad = 5.7 degrees, ~65 encoder ticks). Bigger =
#: clearer signal but a harder jerk; the servos' speed limit also starts to show.
STEP = 0.1

#: Largest --step accepted, radians: a typo shouldn't swing a joint by a lot.
MAX_STEP = 0.2

#: Up-and-back pairs per joint. More = steadier medians, longer test.
REPEATS = 3

#: How long each jump is held, s. Must be long enough for the joint to settle.
HOLD_S = 1.5

#: Highest --hz accepted on the real arm (each tick does one read and one write).
MAX_HZ = 200

#: Poses the steps can be made from (--pose), joint angles in radians.
#:   home:  HOME_Q, gripper 22 cm forward and 15 cm up. The shoulder lift holds almost no
#:          gravity torque here (0.03 N m in the sim); the elbow 0.40.
#:   reach: gripper 33 cm forward, 15 cm up, level. The shoulder lift holds 14x more (0.34 N m),
#:          the elbow and wrist about the same. Comparing the two shows whether joints stop
#:          short because of load (soft servo: the gap grows) or friction (it doesn't).
TEST_POSES = {
    "home": HOME_Q,
    "reach": np.array([0.0, -0.34, 0.96, -0.62, 0.0]),
}


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", choices=["sim", "real"], default="sim")
    p.add_argument("--port", default=None, help='real arm serial port, e.g. "COM5" or "/dev/ttyACM0"')
    p.add_argument("--pose", choices=list(TEST_POSES), default="home",
                   help="pose the steps are made from (see TEST_POSES)")
    p.add_argument("--joints", nargs="+", choices=JOINT_NAMES, default=list(JOINT_NAMES),
                   help="joints to test (default: all five)")
    p.add_argument("--step", type=float, default=STEP, help=f"jump size, rad (at most {MAX_STEP})")
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--hz", type=float, default=CONTROL_HZ,
                   help=f"readings per second (real arm only; default {CONTROL_HZ}, at most {MAX_HZ})")
    p.add_argument("--yes", action="store_true", help="don't ask before moving the real arm")
    p.add_argument("--out", type=Path, default=None, help="CSV path (default results/step_<arm>_<hz>hz.csv)")

    args = p.parse_args()
    if args.arm == "real" and args.port is None:
        p.error("--arm real needs --port")
    if not 0 < args.step <= MAX_STEP:
        p.error(f"--step must be in (0, {MAX_STEP}] rad")
    if args.arm == "sim" and args.hz != CONTROL_HZ:
        p.error(f"the sim steps at {CONTROL_HZ} Hz; --hz is for the real arm")
    if not 0 < args.hz <= MAX_HZ:
        p.error(f"--hz must be in (0, {MAX_HZ}]")

    return args


def make_arm(args: argparse.Namespace):
    """The sim arm at the test pose, or the real arm enabled where it rests (after asking)."""
    if args.arm == "sim":
        from so101ik.sim import SimArm  # here, so the real-arm path never needs MuJoCo

        return SimArm(q0=TEST_POSES[args.pose])

    if not args.yes:
        input(f"The arm will move to the {args.pose} pose over a few seconds, then jump each of "
              f"{', '.join(args.joints)} by {args.step} rad and back. Clear the space around it, "
              f"then press Enter (Ctrl-C to cancel). ")

    arm = RealArm(args.port)
    try:
        arm.enable()
    except Exception:
        arm.close()  # torque off again if enabling failed half-way
        raise

    return arm


def summary_rows(log: dict, events: list, hz: float) -> list[dict]:
    """Median metrics over repeats, per joint and direction."""
    rows = []
    joints_in_order = list(dict.fromkeys(e.joint for e in events))  # unique, first-seen order

    for joint in joints_in_order:
        for direction in (+1, -1):
            chosen = [e for e in events if e.joint == joint and np.sign(e.step) == direction]
            metrics = [step_metrics(log, e, hz) for e in chosen]
            median = {key: median_of_finite([m[key] for m in metrics]) for key in metrics[0]}
            rows.append({"joint": JOINT_NAMES[joint], "dir": "+" if direction > 0 else "-", **median})

    return rows


def median_of_finite(values: list[float]) -> float:
    """Median of the values that aren't NaN (a level never reached), or NaN if none are."""
    finite = [v for v in values if np.isfinite(v)]

    return float(np.median(finite)) if finite else float("nan")


def print_summary(rows: list[dict], log: dict, arm_name: str) -> None:
    """The per-joint table, then the serial read time (real arm)."""
    after = "  ".join(f"{n} tick" for n in TICKS_AFTER)
    print(f"\n{arm_name}: progress (fraction of the way) after  {after}   time to 10/50/90% (ms)"
          f"   overshoot  rests short by (mrad)")

    for row in rows:
        progress = "  ".join(f"{row[f'after_{n}']:6.2f}" for n in TICKS_AFTER)
        times = " / ".join(f"{row[k]:3.0f}" for k in ("t10_ms", "t50_ms", "t90_ms"))
        print(f"  {row['joint']:14s} {row['dir']}   {progress}          {times}"
              f"        {row['overshoot_pct']:4.0f}%      {row['steady_gap_mrad']:5.1f}")

    # A time can't come out shorter than the first reading after the jump.
    first_ms = 1000 * float(np.diff(log["t_read"]).mean())
    print(f"(readings every ~{first_ms:.0f} ms: a time equal to that means 'already past it at "
          f"the first reading')")

    if arm_name == "real":
        read_ms = log["read_ms"]
        print(f"serial read: mean {read_ms.mean():.1f} ms, p95 {np.percentile(read_ms, 95):.1f} ms, "
              f"max {read_ms.max():.1f} ms")


def write_csv(log: dict, commands: np.ndarray, path: Path) -> None:
    """One line per reading: times, measured joints, commanded joints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["t_read", "t_write", "read_ms"] + [f"q{i}" for i in range(5)] + [f"q_cmd{i}" for i in range(5)]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k in range(len(commands)):
            writer.writerow([log["t_read"][k], log["t_write"][k], log["read_ms"][k],
                             *log["q"][k], *commands[k]])


def main() -> None:
    args = parse_args()
    joints = [JOINT_NAMES.index(name) for name in args.joints]

    arm = make_arm(args)
    try:
        commands, events = step_plan(arm.read_q(), TEST_POSES[args.pose], joints, args.step, args.repeats,
                                     HOLD_S, args.hz)
        log = run_plan(arm, commands, args.hz)
    finally:
        arm.close()  # the real arm parks where it started, then torque goes off

    print_summary(summary_rows(log, events, args.hz), log, args.arm)
    if args.arm == "real":
        print(f"serial reads that failed twice (last reading reused): {arm.read_failures}")

    pose = "" if args.pose == "home" else f"_{args.pose}"
    path = args.out or Path("results") / f"step_{args.arm}_{args.hz:g}hz{pose}.csv"
    write_csv(log, commands, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
