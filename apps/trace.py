"""Trace a shape (circle or square) in the air with a chosen controller, and log how well it did.

Examples (from the repo root)::

    uv run python apps/trace.py --controller tuned --shape square --viewer
    uv run python apps/trace.py --controller naive --shape circle --level --speed 0.3
    uv run python apps/trace.py --controller tuned --shape circle --scenario overhead --viewer
    uv run python apps/trace.py --controller policy --policy policies/v1.npz --viewer
    uv run python apps/trace.py --arm real --port /dev/ttyACM0 --controller tuned --period 16 --viewer

In the viewer: space pauses/resumes, right arrow steps one tick while paused (sim only).

With ``--arm real`` the arm is enabled where it rests (no jump), and at the end (or on Ctrl-C)
it moves back to that pose before torque goes off. ``--viewer`` then shows a mirror: the sim
arm copies the real one's measured angles, with the target and path drawn on it. The default
speed on the real arm is REAL_DEFAULT_SPEED, not 1.0.

Each run does a 3 s move to the shape's start point (not scored), then follows the
shape for ``--laps`` laps. It prints RMS tracking errors and writes a CSV plus a PNG plot (desired vs.
actual path, and error over time) to ``results/``.

Read next: ``so101ik/loop.py`` (the control loop this app runs).
"""

import argparse
import csv
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import RealArm
from so101ik.controllers import CONTROLLER_NAMES, make_controller
from so101ik.kinematics import HOME_Q, Kinematics
from so101ik.loop import run_trace
from so101ik.plots import trace_figure
from so101ik.trajectories import SCENARIOS, circle, square

#: Time allowed to move from wherever the arm is to the shape's start point, seconds.
APPROACH_S = 3.0

#: How many recent gripper positions the viewer trail shows.
TRAIL_POINTS = 300

#: Speed (fraction of the max joint speed) on the real arm when --speed isn't given. Start slow:
#: higher = faster laps and approach, but a wrong mapping or a bad controller hits harder.
REAL_DEFAULT_SPEED = 0.3


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])

    # What runs it.
    p.add_argument("--arm", choices=["sim", "real"], default="sim")
    p.add_argument("--port", default=None, help='real arm serial port, e.g. "/dev/ttyACM0" or "COM5"')
    p.add_argument("--controller", choices=CONTROLLER_NAMES, default="tuned")
    p.add_argument("--policy", type=Path, default=Path("policies/v1.npz"),
                   help="exported policy for --controller policy")

    # The shape and how fast to trace it.
    p.add_argument("--shape", choices=["circle", "square"], default="square")
    p.add_argument("--level", action="store_true", help="also keep the gripper level (pitch 0)")
    p.add_argument("--speed", type=float, default=None,
                   help=f"fraction of max joint speed, (0, 1] (default 1.0; {REAL_DEFAULT_SPEED} on the real arm)")
    p.add_argument("--period", type=float, default=8.0, help="seconds per lap")
    p.add_argument("--laps", type=int, default=2)

    # Where the shape is.
    p.add_argument("--scenario", choices=list(SCENARIOS), default="default",
                   help="named center/size preset (see trajectories.SCENARIOS)")
    p.add_argument("--size", type=float, default=None,
                   help="square side / circle diameter, m (overrides the scenario)")
    p.add_argument("--center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="shape center, m (overrides the scenario)")

    # Output.
    p.add_argument("--viewer", action="store_true",
                   help="show the MuJoCo viewer (with --arm real: a mirror of the real arm)")
    p.add_argument("--out", type=Path, default=None, help="CSV path (default: results/trace_*.csv)")

    args = p.parse_args()
    if args.arm == "real" and args.port is None:
        p.error("--arm real needs --port")
    if args.speed is None:
        args.speed = REAL_DEFAULT_SPEED if args.arm == "real" else 1.0

    # Fill center/size from the scenario unless given explicitly.
    scenario = SCENARIOS[args.scenario]
    args.center = args.center if args.center is not None else list(scenario["center"])
    args.size = args.size if args.size is not None else scenario["size"]

    return args


def controller_label(args: argparse.Namespace) -> str:
    """Short name for plots and files: "naive", "tuned", "fitted", or "policy-<run>"."""
    return f"policy-{args.policy.stem}" if args.controller == "policy" else args.controller


def make_shape(args: argparse.Namespace):
    """Build the target function chosen on the command line."""
    center = np.array(args.center)

    if args.shape == "circle":
        return circle(center, args.size / 2, args.period, level=args.level, speed=args.speed)

    return square(center, args.size, args.period, level=args.level, speed=args.speed)


def make_arm(args: argparse.Namespace):
    """Create the arm: the simulator, or the real arm enabled where it rests.

    Returns:
        ``(arm, display)``: the arm to drive, and the SimArm whose viewer shows the run (the arm
        itself in sim, a mirror for the real arm), or None without --viewer.
    """
    if args.arm == "sim":
        from so101ik.sim import SimArm  # imported here so the real-arm path never needs MuJoCo

        arm = SimArm(viewer=args.viewer, q0=HOME_Q)
        return arm, (arm if args.viewer else None)

    arm = RealArm(args.port)
    try:
        arm.enable()
    except Exception:
        arm.close()  # torque off again if enabling failed half-way
        raise

    display = None
    if args.viewer:
        from so101ik.sim import SimArm

        display = SimArm(viewer=True, q0=arm.read_q())

    return arm, display


def viewer_callback(display, shape, period: float, mirror: bool):
    """An on_tick callback that draws target, desired path and the gripper's trail.

    Args:
        display: The SimArm whose viewer to draw in.
        shape: Target as a function of time.
        period: Seconds per lap (for drawing the whole path).
        mirror: True if ``display`` is a mirror of the real arm: it then copies the measured
            joint angles each tick.
    """
    desired = np.array([shape(t).pos for t in np.linspace(0, period, 200)])
    trail = []

    def on_tick(row: dict) -> None:
        if mirror:
            display.reset(row["q"])
        trail.append(row["x"][:3])
        del trail[:-TRAIL_POINTS]
        display.set_target_marker(row["target"], desired_path=desired, trail=np.array(trail))

    return on_tick


def summarize(rows: list[dict], level: bool) -> dict:
    """RMS and max tracking errors over the scored part of the run."""
    err = np.array([row["err"] for row in rows])
    pos_mm = 1000 * np.linalg.norm(err[:, :3], axis=1)
    stats = {"rms_pos_mm": float(np.sqrt(np.mean(pos_mm**2))), "max_pos_mm": float(pos_mm.max()),
             "mean_step_us": float(np.mean([row["step_us"] for row in rows]))}

    if level:
        stats["rms_pitch_deg"] = float(np.rad2deg(np.sqrt(np.mean(err[:, 3] ** 2))))

    return stats


def write_csv(rows: list[dict], path: Path) -> None:
    """One line per tick: time, target pose, actual pose, joints, commands, compute time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (["t"] + [f"target_{k}" for k in ("x", "y", "z", "pitch", "roll")]
              + [f"actual_{k}" for k in ("x", "y", "z", "pitch", "roll")]
              + [f"q{i}" for i in range(5)] + [f"q_cmd{i}" for i in range(5)] + ["step_us"])

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for row in rows:
            tg = row["target"]
            writer.writerow([row["t"], *tg.pos, tg.pitch, tg.roll, *row["x"], *row["q"],
                             *row["q_cmd"], row["step_us"]])


def save_plot(rows: list[dict], args: argparse.Namespace, path: Path) -> None:
    """Save the two-panel trace figure (see so101ik/plots.py) as a PNG."""
    title = (f"{controller_label(args)}, {args.shape}{' (level)' if args.level else ''}, "
             f"speed {args.speed}, {args.period:g} s/lap")
    fig = trace_figure(rows, np.array(args.center), title, show_pitch=args.level)
    fig.savefig(path, dpi=120)


def main() -> None:
    args = parse_args()
    shape = make_shape(args)

    arm, display = make_arm(args)
    policy_path = args.policy if args.controller == "policy" else None
    controller = make_controller(args.controller, Kinematics(), policy_path)
    on_tick = None
    if display is not None:
        on_tick = viewer_callback(display, shape, args.period, mirror=display is not arm)

    try:
        rows = run_trace(arm, controller, shape, args.period, args.laps, APPROACH_S, on_tick)
    finally:
        arm.close()  # the real arm parks, then torque goes off
        if display is not None and display is not arm:
            display.close()

    stats = summarize(rows, args.level)
    print(", ".join(f"{k} {v:.2f}" for k, v in stats.items()))
    if args.arm == "real":
        print(f"serial reads that failed twice (last reading reused): {arm.read_failures}")

    # Results file name, e.g. trace_sim_tuned_circle_overhead_level.csv
    scenario = "" if args.scenario == "default" else f"_{args.scenario}"
    level = "_level" if args.level else ""
    name = f"trace_{args.arm}_{controller_label(args)}_{args.shape}{scenario}{level}"
    csv_path = args.out or Path("results") / f"{name}.csv"

    write_csv(rows, csv_path)
    save_plot(rows, args, csv_path.with_suffix(".png"))
    print(f"wrote {csv_path} and {csv_path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
