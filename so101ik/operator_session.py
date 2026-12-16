"""What the real-arm evaluations share: building controllers, starting the arm, the pause menu.

``apps/eval_pairs.py`` and ``apps/eval_square.py`` both run several controllers in one session on
an arm that someone is watching. The space bar stops the arm at any moment (``pause_check``), and a
small menu then asks what to do with the interrupted part (``ask_what_next``).

Numpy only (runtime-safe): the sim arm is imported only when it is asked for.

Read next: ``apps/eval_pairs.py``.
"""

from pathlib import Path
from typing import Callable

from so101ik.arm import Arm, RealArm
from so101ik.controllers import DLS_PRESETS, Controller, make_controller
from so101ik.keys import KeyReader
from so101ik.kinematics import Kinematics

#: Who takes part by default: textbook IK, damped least squares with the gain that suits the real
#: servos, and the three final policies (a name that isn't a DLS preset is policies/<name>.npz).
CONTROLLERS = ["naive", "fitted", "v31", "v35", "v36_sw"]

#: Where the exported policies are.
POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"


class PausePressed(Exception):
    """The operator pressed space: abandon what is running and ask what to do."""


def load_controllers(names: list[str]) -> dict[str, Controller]:
    """Build every controller before the arm moves, so a missing file shows up at once.

    Args:
        names: DLS presets, or policy names (policies/<name>.npz).

    Returns:
        Name -> controller, in the same order.
    """
    kin = Kinematics()
    controllers = {}

    for name in names:
        if name in DLS_PRESETS:
            controllers[name] = make_controller(name, kin)
        else:
            controllers[name] = make_controller("policy", kin, POLICY_DIR / f"{name}.npz")

    return controllers


def start_arm(kind: str, port: str | None, plan: str, viewer: bool = False) -> Arm:
    """The sim arm with servos like the real ones, or the real arm enabled where it rests.

    Args:
        kind: "sim" or "real".
        port: The real arm's serial port, e.g. "COM7".
        plan: What is about to happen, shown before the real arm moves.
        viewer: Sim only: open the viewer and run in real time.

    Returns:
        The arm, ready to be commanded. The caller closes it.
    """
    if kind == "sim":
        from so101ik.actuator import FITTED_ACTUATOR
        from so101ik.sim import SimArm  # here, so the real-arm path never needs MuJoCo

        return SimArm(viewer=viewer, actuator=FITTED_ACTUATOR)

    arm = RealArm(port)
    try:
        for problem in arm.calibration_mismatches():
            print(f"WARNING, the calibration file doesn't match the servos: {problem}")

        input(f"{plan} SPACE stops the arm. Press Enter to start (Ctrl-C to cancel). ")
        arm.enable()
    except BaseException:
        arm.close()  # torque off again if enabling failed half-way, or on Ctrl-C
        raise

    return arm


def pause_check(keys: KeyReader) -> Callable[[], None]:
    """A function to call every tick: it raises PausePressed once space has been pressed."""

    def check() -> None:
        if keys.poll() == " ":
            raise PausePressed

    return check


def ask_what_next(arm: Arm, keys: KeyReader, can_fail: bool = True) -> str:
    """Hold the arm still and ask what to do with the part that was interrupted.

    Args:
        arm: The arm (enabled, if real).
        keys: Where the answer comes from.
        can_fail: Offer "count it as a failure".

    Returns:
        "r" (do it again), "s" (skip), "f" (count as a failure) or "q" (save and stop).
    """
    # Command the measured pose, so an arm that was pushing against something relaxes.
    arm.write_q_cmd(arm.read_q())

    fail = "   F: count it as a failure" if can_fail else ""
    print(f"  PAUSED.  SPACE/R: do it again from its start   S: skip it{fail}   Q: stop", flush=True)
    key = keys.wait(" rsfq" if can_fail else " rsq")

    return "r" if key == " " else key
