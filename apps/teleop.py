"""Drive the arm with a gamepad, switching between controllers live.

Examples (from the repo root)::

    uv run python apps/teleop.py --arm sim
    uv run python apps/teleop.py --arm real --port /dev/ttyACM0 --viewer
    uv run python apps/teleop.py --arm real --port COM5          (native Windows, no viewer)

Controls (Xbox layout; stand behind the arm, facing the way it points at shoulder_pan = 0):

    left stick      move forward/back and left/right
    triggers        right = up, left = down
    right stick     pitch (up = tip up) and roll (left/right)
    A               next controller: naive -> tuned -> fitted -> policy
    X               next orientation preset: position -> level -> full
    LB / RB         speed down / up (steps of 0.1)
    B               park and exit (Ctrl-C does the same)

The setpoint starts where the gripper is. On the real arm, torque comes on holding the
current pose, and on exit the arm moves back to that pose before torque goes off.

Read next: ``so101ik/gamepad.py`` (setpoint, limits and pad reading).
"""

import argparse
import time
from pathlib import Path

import so101ik  # noqa: F401  (first: sets one BLAS thread before numpy loads)

import numpy as np

from so101ik.arm import CONTROL_HZ, RealArm
from so101ik.controllers import CONTROLLER_NAMES, apply_dq, make_controller
from so101ik.gamepad import (WORKSPACE, Gamepad, Setpoint, change_speed, clamp_to_workspace,
                             integrate, next_preset, to_target)
from so101ik.kinematics import HOME_Q, Kinematics

#: Speed fraction on the real arm when --speed isn't given (start slow; see trace.py).
REAL_DEFAULT_SPEED = 0.3

#: How often --debug prints the raw pad state, s.
DEBUG_EVERY_S = 1.0


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", choices=["sim", "real"], default="sim")
    p.add_argument("--port", default=None, help='real arm serial port, e.g. "/dev/ttyACM0" or "COM5"')
    p.add_argument("--policy", type=Path, default=Path("policies/v24.npz"),
                   help="exported policy for the 'policy' controller")
    p.add_argument("--controller", choices=CONTROLLER_NAMES, default="tuned",
                   help="controller to start with")
    p.add_argument("--speed", type=float, default=None,
                   help=f"starting speed fraction (default 1.0; {REAL_DEFAULT_SPEED} on the real arm)")
    p.add_argument("--viewer", action="store_true",
                   help="real arm: also show a sim mirror (needs MuJoCo; the sim always has a viewer)")
    p.add_argument("--debug", action="store_true", help="print the raw pad state once a second")

    args = p.parse_args()
    if args.arm == "real" and args.port is None:
        p.error("--arm real needs --port")
    if args.speed is None:
        args.speed = REAL_DEFAULT_SPEED if args.arm == "real" else 1.0

    return args


def make_arm(args: argparse.Namespace):
    """The arm to drive, and the SimArm whose viewer shows the target (or None).

    Returns:
        ``(arm, display)``: in sim both are the same SimArm (with a viewer); on the real arm,
        the enabled RealArm and a mirror SimArm if --viewer, else None.
    """
    if args.arm == "sim":
        from so101ik.sim import SimArm  # imported here so the real-arm path never needs MuJoCo

        arm = SimArm(viewer=True, q0=HOME_Q)
        return arm, arm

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


def make_controllers(args: argparse.Namespace, kin: Kinematics) -> dict:
    """One controller per name in CONTROLLER_NAMES (the policy only if its file exists)."""
    controllers = {}

    for name in CONTROLLER_NAMES:
        if name == "policy" and not args.policy.exists():
            print(f"no policy at {args.policy}: the 'policy' controller is left out")
            continue
        controllers[name] = make_controller(name, kin, args.policy if name == "policy" else None)

    return controllers


def start_setpoint(q: np.ndarray, kin: Kinematics, speed: float) -> Setpoint:
    """A setpoint at the gripper's current pose (position preset).

    If that pose is outside WORKSPACE the first tick pulls it inside, so the arm will move
    there; on a real arm that waits for Enter first.

    Args:
        q: Current joint angles, shape (5,), radians.
        kin: Kinematics.
        speed: Starting speed fraction.

    Returns:
        The setpoint.
    """
    x = kin.task(q)
    sp = Setpoint(pos=x[:3], pitch=float(x[3]), roll=float(x[4]), preset="position", speed=speed)

    inside = clamp_to_workspace(sp.pos)
    if np.linalg.norm(inside - sp.pos) > 1e-6:
        print(f"the gripper is outside the workspace {WORKSPACE}; the first move takes it to "
              f"{np.round(inside, 3)} at speed {speed}")

    return sp


def handle_buttons(pressed: set, sp: Setpoint, state: dict) -> bool:
    """Act on the buttons pressed this tick. Returns False when it's time to stop (B).

    Args:
        pressed: Names of buttons that went down this tick.
        sp: The setpoint (its preset and speed are changed in place).
        state: {"names": [controller names], "current": index, "controllers": {name: ctl}}.
    """
    if "b" in pressed:
        return False

    if "a" in pressed:
        state["current"] = (state["current"] + 1) % len(state["names"])
        name = state["names"][state["current"]]
        state["controllers"][name].reset()  # e.g. the policy's previous action
        print(f"controller: {name}")
    if "x" in pressed:
        sp.preset = next_preset(sp.preset)
        print(f"preset: {sp.preset}")
    if "lb" in pressed or "rb" in pressed:
        sp.speed = change_speed(sp.speed, +1 if "rb" in pressed else -1)
        print(f"speed: {sp.speed:.1f}")

    return True


def teleop_loop(arm, display, pad: Gamepad, state: dict, kin: Kinematics, sp: Setpoint,
                debug: bool) -> None:
    """Read the pad, move the setpoint, run the current controller, at CONTROL_HZ until B.

    The command q_cmd carries over when switching controllers (each one adds its step to it).
    """
    dt = 1.0 / CONTROL_HZ
    q_cmd = arm.read_q()
    held_before: dict = {}
    next_tick = last_debug = time.perf_counter()

    while True:
        # Gamepad: buttons act once per press, sticks move the setpoint.
        axes, held = pad.poll()
        pressed = {name for name, down in held.items() if down and not held_before.get(name)}
        held_before = held
        if not handle_buttons(pressed, sp, state):
            return
        sp = integrate(sp, axes, dt, kin)
        sp.pos = clamp_to_workspace(sp.pos)
        target = to_target(sp)

        # One controller step, added to the command.
        q = arm.read_q()
        controller = state["controllers"][state["names"][state["current"]]]
        q_cmd = apply_dq(q_cmd, controller.step(q, q_cmd, target), kin)
        arm.write_q_cmd(q_cmd)

        # Show it, and hold the rate (a sim without a real clock is paced here too).
        if display is not None:
            if display is not arm:
                display.reset(arm.read_q())
            display.set_target_marker(target)
        if debug and time.perf_counter() - last_debug >= DEBUG_EVERY_S:
            print({k: round(v, 2) for k, v in axes.items()}, {k for k, v in held.items() if v})
            last_debug = time.perf_counter()
        next_tick += dt
        time.sleep(max(0.0, next_tick - time.perf_counter()))


def main() -> None:
    args = parse_args()
    kin = Kinematics()
    pad = Gamepad()
    arm, display = make_arm(args)

    try:
        controllers = make_controllers(args, kin)
        names = list(controllers)
        state = {"names": names, "current": names.index(args.controller), "controllers": controllers}
        sp = start_setpoint(arm.read_q(), kin, args.speed)
        if args.arm == "real" and np.linalg.norm(clamp_to_workspace(sp.pos) - sp.pos) > 1e-6:
            input("press Enter to let it move there (Ctrl-C to quit)... ")

        print(f"controller: {args.controller}, preset: {sp.preset}, speed: {sp.speed:.1f}  (B to exit)")
        teleop_loop(arm, display, pad, state, kin, sp, args.debug)
    except KeyboardInterrupt:
        print("\nstopped by Ctrl-C")
    finally:
        arm.close()  # the real arm parks, then torque goes off
        if display is not None and display is not arm:
            display.close()
        pad.close()


if __name__ == "__main__":
    main()
