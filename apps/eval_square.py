"""Trace a square with every controller in turn, then draw them side by side.

Examples (from the repo root)::

    uv run python apps/eval_square.py --port COM7 --speed 1.0             # ~4 min on the real arm
    uv run python apps/eval_square.py --arm sim --speed 1.0               # the same in the sim
    uv run python apps/eval_square.py --plot results/square_real_s1 results/square_sim_s1

The square is 25 cm wide, upright, 30 cm in front of the arm; a lap takes 16 s, so the target
moves at about 6 cm/s. Each controller starts from the same pose, gets 3 s to reach the first
corner, then is scored for two laps. ``--level`` also asks it to keep the gripper level.

Two errors are reported, because a servo arm always trails a moving target a little:

* **tracking**: distance from where the target is *now* (being late counts).
* **shape**: distance from the nearest point of the square (being late doesn't count).

SPACE stops the arm: then SPACE or R redoes that controller, S skips it, Q stops. Each finished
run is saved in ``results/square_<arm>_s<speed>/<controller>.npz`` (``so101ik/ticks.py`` lists the
arrays), and the same command does only the ones still missing. ``--plot`` redraws the figure from
saved runs; with two folders it draws both, e.g. the real arm over the sim.

Read next: ``so101ik/loop.py`` (run_trace), ``so101ik/plots.py`` (the figure).
"""

import argparse
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import CONTROL_HZ, Arm
from so101ik.controllers import Controller
from so101ik.keys import KeyReader
from so101ik.kinematics import HOME_Q
from so101ik.loop import run_trace
from so101ik.operator_session import (CONTROLLERS, PausePressed, ask_what_next, load_controllers,
                                      pause_check, start_arm)
from so101ik.pairs import reset_to
from so101ik.plots import compare_traces_figure
from so101ik.ticks import effort, load_ticks, save_ticks
from so101ik.trajectories import DEFAULT_CENTER, DEFAULT_SIZE, square

#: Seconds per lap. Shorter = a faster target: larger errors, dominated by how late the servos are.
PERIOD_S = 16.0

#: Scored laps. The second shows whether the first repeats.
LAPS = 2

#: Unscored time to reach the first corner, seconds.
APPROACH_S = 3.0

#: Points per side when measuring the distance to the square's outline (25 cm / 500 = 0.5 mm apart).
OUTLINE_POINTS = 500


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", choices=["sim", "real"], default="real")
    p.add_argument("--port", default=None, help='real arm serial port, e.g. "COM7" or "/dev/ttyACM0"')
    p.add_argument("--speed", type=float, default=1.0, help="fraction of the max joint speed, (0, 1]")
    p.add_argument("--level", action="store_true", help="also keep the gripper level (pitch 0)")
    p.add_argument("--controllers", nargs="+", default=CONTROLLERS, help="DLS presets or policy names")
    p.add_argument("--viewer", action="store_true", help="sim only: watch it in real time")
    p.add_argument("--out", type=Path, default=None, help="results folder (default: see above)")
    p.add_argument("--plot", type=Path, nargs="+", default=None, metavar="FOLDER",
                   help="don't run anything: draw these folders' runs, the first one on top")

    args = p.parse_args()
    if args.plot is None and args.arm == "real" and args.port is None:
        p.error("--arm real needs --port")
    if not 0 < args.speed <= 1:
        p.error("--speed must be in (0, 1]")
    if args.out is None:
        level = "_level" if args.level else ""
        args.out = Path("results") / f"square_{args.arm}_s{args.speed:g}{level}"

    return args


def trace_once(arm: Arm, controller: Controller, shape, keys: KeyReader) -> list[dict] | str:
    """Trace the square with one controller, repeating it as often as the operator asks.

    Args:
        arm: The arm (enabled, if real).
        controller: The controller.
        shape: Target as a function of time.
        keys: The operator's keys.

    Returns:
        The log of the scored laps, or "s" (skip this one) or "q" (stop).

    Raises:
        KeyboardInterrupt: If Ctrl-C cut the trace short.
    """
    check = pause_check(keys)

    def on_tick(row: dict) -> None:
        row["telemetry"] = arm.read_telemetry()
        check()

    while True:
        try:
            reset_to(arm, HOME_Q, check)
            rows = run_trace(arm, controller, shape, PERIOD_S, LAPS, APPROACH_S, on_tick)
        except PausePressed:
            choice = ask_what_next(arm, keys, can_fail=False)
            if choice == "r":
                continue
            return choice

        if len(rows) < int(LAPS * PERIOD_S * CONTROL_HZ):
            raise KeyboardInterrupt  # run_loop catches Ctrl-C itself and returns early
        return rows


def square_outline() -> np.ndarray:
    """Points along the square, shape (4 * OUTLINE_POINTS, 3), metres."""
    shape = square(np.array(DEFAULT_CENTER), DEFAULT_SIZE, PERIOD_S)
    times = np.linspace(0, PERIOD_S, 4 * OUTLINE_POINTS, endpoint=False)

    return np.array([shape(t).pos for t in times])


def measure(run: dict[str, np.ndarray], outline: np.ndarray) -> dict[str, float]:
    """The two errors described in the module docstring, plus the pitch error.

    Args:
        run: The arrays of one run (see so101ik/ticks.py).
        outline: Points along the square, shape (N, 3), metres.

    Returns:
        RMS and largest errors in millimetres, and the RMS pitch error in degrees.
    """
    tracking = 1000 * np.linalg.norm(run["err"][:, :3], axis=1)
    to_outline = np.linalg.norm(run["x"][:, None, :3] - outline[None], axis=2)  # (T, N)
    shape = 1000 * to_outline.min(axis=1)

    return {
        "tracking_rms_mm": float(np.sqrt(np.mean(tracking**2))),
        "tracking_max_mm": float(tracking.max()),
        "shape_rms_mm": float(np.sqrt(np.mean(shape**2))),
        "shape_max_mm": float(shape.max()),
        "pitch_rms_deg": float(np.rad2deg(np.sqrt(np.mean(run["err"][:, 3] ** 2)))),
    }


def load_folder(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    """Every saved run in a folder, controller -> arrays, in the usual order of controllers."""
    paths = {path.stem: path for path in folder.glob("*.npz")}
    names = [name for name in CONTROLLERS if name in paths] + sorted(paths.keys() - set(CONTROLLERS))

    return {name: load_ticks(paths[name]) for name in names}


def report(folders: list[Path]) -> None:
    """Print a Markdown table per folder, and save the figure in the first one."""
    outline = square_outline()
    sessions = {folder.name: load_folder(folder) for folder in folders}

    for folder_name, runs in sessions.items():
        print(f"\n### {folder_name}\n")
        print("| controller | tracking error, mm: RMS / max | shape error, mm: RMS / max | pitch RMS, deg | effort |")
        print("|---|---|---|---|---|")

        for name, run in runs.items():
            m = measure(run, outline)
            # Without --level the pitch is free, so its error means nothing.
            pitch = f"{m['pitch_rms_deg']:.1f}" if run["weights"][0, 0] > 0 else "(free)"
            value, unit = effort(run)
            effort_text = f"{value:.2f} {unit}" if np.isfinite(value) else "-"
            print(f"| {name} | {m['tracking_rms_mm']:.1f} / {m['tracking_max_mm']:.1f} "
                  f"| {m['shape_rms_mm']:.1f} / {m['shape_max_mm']:.1f} | {pitch} | {effort_text} |")

    figure_path = folders[0] / ("square_vs_" + folders[1].name if len(folders) > 1 else "square")
    fig = compare_traces_figure(sessions, np.array(DEFAULT_CENTER))
    for suffix in (".png", ".pdf"):
        fig.savefig(figure_path.with_suffix(suffix), dpi=200)
    print(f"\nwrote {figure_path}.png and .pdf")


def run_session(args: argparse.Namespace) -> None:
    """Trace with every controller that has no saved run yet."""
    controllers = load_controllers(args.controllers)
    todo = [name for name in args.controllers if not (args.out / f"{name}.npz").exists()]
    if not todo:
        return

    shape = square(np.array(DEFAULT_CENTER), DEFAULT_SIZE, PERIOD_S, args.level, args.speed)
    seconds = len(todo) * (APPROACH_S + LAPS * PERIOD_S + 5)
    plan = f"Squares with {', '.join(todo)} at speed {args.speed:g}, about {seconds / 60:.0f} min."
    arm = start_arm(args.arm, args.port, plan, args.viewer)

    try:
        with KeyReader() as keys:
            for name in todo:
                print(f"{name} ...", flush=True)
                result = trace_once(arm, controllers[name], shape, keys)
                if result == "q":
                    break
                if result != "s":
                    save_ticks(result, args.out / f"{name}.npz")
    except KeyboardInterrupt:
        print("\nstopped: the unfinished square isn't saved")
    finally:
        arm.close()  # the real arm parks where it started, then torque goes off


def main() -> None:
    args = parse_args()
    if args.plot is not None:
        report(args.plot)
        return

    run_session(args)
    if list(args.out.glob("*.npz")):
        report([args.out])


if __name__ == "__main__":
    main()
