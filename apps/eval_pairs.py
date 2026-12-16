"""Evaluate controllers on random-to-random moves, on the real arm or in the sim.

Examples (from the repo root)::

    uv run python apps/eval_pairs.py --port COM7 --speed 0.3 --pairs 1 --out results/pairs_trial
    uv run python apps/eval_pairs.py --port COM7 --speed 1.0      # the full session: 200 legs
    uv run python apps/eval_pairs.py --arm sim --speed 1.0        # the same legs in the sim
    uv run python apps/eval_pairs.py --arm sim --viewer --pairs 1 # rehearse, with the keys

Every controller does every leg of every pair, taking turns (see ``so101ik/pairs.py``). A leg is
8 s, plus about 2 to 5 s for a script to put the arm at the next leg's start.

**Keys, at any moment:** SPACE stops the arm where it is. Then:

* SPACE or R: do this leg again from its start (a leg is never scored with a pause in it)
* S: skip it. It counts nowhere, so use it for outside trouble (a snagged cable, a bumped table).
* F: count it as a failure, e.g. if the controller got the arm stuck.
* Q: save and stop.

Touching or sliding on the table is allowed and is scored like anything else.

Every finished leg is saved at once, in ``results/pairs_<arm>_s<speed>/``: a row in ``legs.csv``
and every tick in ``ticks/``. Run the same command again to carry on where it stopped.

The gripper pose comes from the arm's own joint encoders, not an outside measurement.

Read next: ``so101ik/pairs.py``, then ``apps/summarize_pairs.py``.
"""

import argparse
import csv
import json
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import RealArm
from so101ik.controllers import DLS_PRESETS, Controller, make_controller
from so101ik.keys import KeyReader
from so101ik.kinematics import Kinematics
from so101ik.pairs import Leg, leg_info, load_pairs, make_schedule, run_leg

#: Who takes part by default: textbook IK, damped least squares with the gain that suits the real
#: servos, and the three final policies (a name that isn't a DLS preset is policies/<name>.npz).
CONTROLLERS = ["naive", "fitted", "v31", "v35", "v36_sw"]

#: Pairs by default. Each is 10 legs with five controllers, about 2 minutes.
N_PAIRS = 20

#: Rough length of a leg with its reset, seconds (for the time estimate only).
LEG_S = 12

POLICY_DIR = Path("policies")


class PausePressed(Exception):
    """The operator pressed space: abandon the current leg and ask what to do."""


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", choices=["sim", "real"], default="real")
    p.add_argument("--port", default=None, help='real arm serial port, e.g. "COM7" or "/dev/ttyACM0"')
    p.add_argument("--speed", type=float, required=True,
                   help="fraction of the max joint speed, (0, 1]")
    p.add_argument("--controllers", nargs="+", default=CONTROLLERS,
                   help=f"DLS presets ({', '.join(DLS_PRESETS)}) or policy names")
    p.add_argument("--pairs", type=int, default=N_PAIRS, help="use the first this many pairs")
    p.add_argument("--viewer", action="store_true", help="sim only: watch it in real time")
    p.add_argument("--out", type=Path, default=None, help="results folder (default: see above)")

    args = p.parse_args()
    if args.arm == "real" and args.port is None:
        p.error("--arm real needs --port")
    if not 0 < args.speed <= 1:
        p.error("--speed must be in (0, 1]")
    if len(set(args.controllers)) < len(args.controllers):
        p.error("--controllers has a name twice")
    if args.out is None:
        args.out = Path("results") / f"pairs_{args.arm}_s{args.speed:g}"

    return args


def load_controllers(names: list[str]) -> dict[str, Controller]:
    """Build every controller before the arm moves, so a missing file shows up at once."""
    kin = Kinematics()
    controllers = {}

    for name in names:
        if name in DLS_PRESETS:
            controllers[name] = make_controller(name, kin)
        else:
            controllers[name] = make_controller("policy", kin, POLICY_DIR / f"{name}.npz")

    return controllers


def open_results(args: argparse.Namespace) -> set[int]:
    """Prepare the results folder, and find the legs an earlier session already finished.

    Returns:
        Numbers of the finished legs.

    Raises:
        SystemExit: If the folder holds a session with other settings (the leg numbers would mean
            different legs).
    """
    settings = {
        "arm": args.arm,
        "speed": args.speed,
        "controllers": args.controllers,
    }
    settings_path = args.out / "settings.json"
    (args.out / "ticks").mkdir(parents=True, exist_ok=True)

    if not settings_path.exists():
        settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    elif json.loads(settings_path.read_text()) != settings:
        raise SystemExit(f"{args.out} holds a session with other settings: choose another --out")

    legs_path = args.out / "legs.csv"
    if not legs_path.exists():
        return set()

    with open(legs_path, newline="") as f:
        return {int(row["leg"]) for row in csv.DictReader(f)}


def save_leg(out: Path, row: dict, ticks: list[dict]) -> None:
    """Append one leg to legs.csv, and write its ticks to their own file.

    Args:
        out: The results folder.
        row: The result row. "failed" and "skipped" legs only fill some of the columns.
        ticks: The leg's log from run_loop (empty if it wasn't scored).
    """
    legs_path = out / "legs.csv"
    is_new = not legs_path.exists()

    with open(legs_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        if is_new:
            writer.writeheader()
        writer.writerow(row)

    if ticks:
        arrays = {key: np.array([t[key] for t in ticks], dtype=np.float32)
                  for key in ("t", "q", "q_cmd", "x", "err")}
        np.savez_compressed(out / "ticks" / f"leg_{row['leg']:03d}_{row['controller']}.npz", **arrays)


#: Columns of legs.csv: pairs.leg_info's, then the scores (see benchmark.py's docstring).
COLUMNS = [
    "leg", "pair", "start", "goal", "controller", "status",
    "speed", "preset", "target_x", "reached", "held", "time_to_reach_s", "time_to_settle_s",
    "final_pos_mm", "final_pitch_deg", "final_roll_deg", "path_len_rad", "step_us",
    "flips_per_s", "flips_tick_per_s", "hand_swing_mm", "hand_swing_deg", "start_error_deg",
]


def make_arm(args: argparse.Namespace, n_legs: int):
    """The sim arm with servos like the real ones, or the real arm enabled where it rests."""
    if args.arm == "sim":
        from so101ik.actuator import FITTED_ACTUATOR
        from so101ik.sim import SimArm  # here, so the real-arm path never needs MuJoCo

        return SimArm(viewer=args.viewer, actuator=FITTED_ACTUATOR)

    arm = RealArm(args.port)
    try:
        for problem in arm.calibration_mismatches():
            print(f"WARNING, the calibration file doesn't match the servos: {problem}")

        input(f"{n_legs} legs at speed {args.speed:g}, about {n_legs * LEG_S / 60:.0f} min. The arm "
              f"will swing all the way round. SPACE stops it. Press Enter to start (Ctrl-C to cancel). ")
        arm.enable()
    except BaseException:
        arm.close()  # torque off again if enabling failed half-way, or on Ctrl-C
        raise

    return arm


def ask_what_next(arm, keys: KeyReader) -> str:
    """Hold the arm still and ask what to do with the abandoned leg.

    Returns:
        "r" (do it again), "s" (skip), "f" (count as a failure) or "q" (save and stop).
    """
    # Command the measured pose, so an arm that was pushing against something relaxes.
    arm.write_q_cmd(arm.read_q())
    print("  PAUSED.  SPACE/R: do this leg again   S: skip it   F: count it as a failure   Q: stop",
          flush=True)
    key = keys.wait(" rsfq")

    return "r" if key == " " else key


def finish_leg(arm, controller: Controller, pair, leg: Leg, speed: float,
               keys: KeyReader) -> tuple[dict, list[dict]] | None:
    """Run a leg, repeating it as often as the operator asks.

    Returns:
        ``(row, ticks)`` to save, or None to stop the session.
    """

    def check() -> None:
        if keys.poll() == " ":
            raise PausePressed

    while True:
        try:
            return run_leg(arm, controller, pair, leg, speed, check)
        except PausePressed:
            choice = ask_what_next(arm, keys)

        if choice == "q":
            return None
        if choice == "s":
            return leg_info(leg, "skipped"), []
        if choice == "f":
            failure = {
                "speed": speed,
                "target_x": float(pair.targets[leg.goal].pos[0]),
                "reached": False,
                "held": False,
            }
            return leg_info(leg, "failed") | failure, []


def describe(row: dict) -> str:
    """One line about a finished leg, for the terminal."""
    if row["status"] != "ok":
        return row["status"]

    verdict = "held" if row["held"] else ("reached, not held" if row["reached"] else "missed")
    return f"{verdict:17s} final {row['final_pos_mm']:6.1f} mm, start off by {row['start_error_deg']:.1f} deg"


def main() -> None:
    args = parse_args()
    pairs = load_pairs()
    if not 1 <= args.pairs <= len(pairs):
        raise SystemExit(f"--pairs must be 1 to {len(pairs)}")

    controllers = load_controllers(args.controllers)
    done = open_results(args)
    schedule = make_schedule(args.pairs, args.controllers)
    todo = [leg for leg in schedule if leg.number not in done]
    print(f"{len(schedule)} legs, {len(schedule) - len(todo)} already done -> {args.out}")
    if not todo:
        return

    arm = make_arm(args, len(todo))
    try:
        with KeyReader() as keys:
            for leg in todo:
                print(f"leg {leg.number + 1}/{len(schedule)}  pair {leg.pair} "
                      f"{'AB'[leg.start]}->{'AB'[leg.goal]}  {leg.controller:8s}", end=" ", flush=True)
                result = finish_leg(arm, controllers[leg.controller], pairs[leg.pair], leg,
                                    args.speed, keys)
                if result is None:
                    break

                save_leg(args.out, *result)
                print(describe(result[0]), flush=True)
    except KeyboardInterrupt:
        print("\nstopped: the unfinished leg isn't saved")
    finally:
        arm.close()  # the real arm parks where it started, then torque goes off

    if args.arm == "real":
        print(f"serial reads that failed twice (last reading reused): {arm.read_failures}")
    print(f"results in {args.out}; tables: uv run python apps/summarize_pairs.py {args.out}")


if __name__ == "__main__":
    main()
