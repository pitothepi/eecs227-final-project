"""Interactive playground: poke at the controllers in your browser, on the sim or the real arm.

Examples (from the repo root)::

    uv run python apps/playground.py                                (WSL2: the simulated arm)
    uv run python apps/playground.py --controller v7a.npz --port 8081
    uv run python apps/playground.py --arm real --serial COM5       (native Windows: the real arm)
    uv run python apps/playground.py --arm real --serial /dev/ttyACM0
    uv run python apps/playground.py --ideal-sim                    (the sim's servos as vendored)
    uv run python apps/playground.py --delay-ms 66 --friction 0.2   (adjust the fitted servos)

Then open the printed URL (http://localhost:8080 by default) in a browser. In the side panel you
pick a controller (DLS presets or any exported policy in ``--policies-dir``) and either drag a
single target around ("Target" mode) or have the arm trace a circle or square whose centre and
plane you drag ("Trajectory" mode). In the sim, "Add arm" adds up to three more arms, each with
its own controller, chasing the same goal, drawn on top of the first in a colour tint: a live
side-by-side comparison.

On the real arm (``--arm real``): torque comes on holding the current pose and the session
starts **paused**: press Resume (or Start on the pad) to let it move. The speed starts at 0.3.
Targets are NOT limited to a workspace: a goal below the table or inside the base will be chased
until the joint limits or the hardware stop it. Ctrl-C here parks the arm where it started and
turns torque off. If MuJoCo is installed, "Add arm" adds simulated arms next to the real one
(each with its own controller and servos, starting at the real arm's pose), and "Snap sim arms
to real arm" puts them back there; without MuJoCo (Windows on ARM) the real arm runs alone.

A gamepad, if one is connected (any brand, Xbox layout), works in both modes:

    left stick, triggers   move the target (Target mode) or the path centre (Trajectory mode).
                           Target mode with orientation assist on: stick up/down = out/in
                           from the base, left/right = swing around it in an arc.
    right stick           pitch (up = tip up) / roll of the target, or of the path
    A                      next controller: naive -> tuned -> fitted -> the --pad-policies
    X                      next orientation preset: position -> level -> full
    LB / RB                speed down / up by 0.1
    Y                      switch Target <-> Trajectory mode
    B                      open / close the gripper (also a button in the panel)
    Start                  pause / resume

The simulated arms use servos fitted to the real arm by default (soft, ~1 tick of extra delay,
stopping a little short; see so101ik/actuator.py and docs/real-arm-characterization.md), so the
sim shows what to expect on the hardware. ``--kp``, ``--kv``, ``--friction`` and ``--delay-ms``
adjust that fit; ``--ideal-sim`` goes back to the stiff, instant servo vendored with the robot's
model, which every policy before 2026-11-27 was trained on. Those set where every arm starts;
each arm's collapsible "Servo" box in the panel then changes its servos live (numbers, or
the Fitted / Ideal buttons), so arms with the same controller and different servos can be
compared side by side.

Ctrl-C here stops it.

Read next: ``so101play/session.py`` (what runs each tick), ``so101play/gui.py`` and
``so101play/pad.py``.
"""

import argparse
import signal
import threading
import time
from pathlib import Path

from so101ik.actuator import FITTED_ACTUATOR, IDEAL_ACTUATOR, Actuator
from so101ik.arm import CONTROL_HZ, RealArm
from so101play.gui import PlaygroundGui
from so101play.pad import DEFAULT_PAD_POLICIES, PadDriver, open_pad, pad_cycle
from so101play.session import Session, controller_choices, run_realtime

#: How long to wait for the sim thread to finish its tick at shutdown, s. (On the real arm it
#: waits as long as it takes: parking while a tick is still talking to the servos would put
#: two conversations on one serial bus.)
SIM_JOIN_TIMEOUT_S = 2.0


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8080, help="web page port (0 = any free port)")
    p.add_argument("--host", default="0.0.0.0",
                   help="interface to listen on; 0.0.0.0 lets Windows reach WSL2 via localhost")
    p.add_argument("--policies-dir", type=Path, default=Path("policies"),
                   help="folder scanned for exported *.npz policies")
    p.add_argument("--controller", default="tuned",
                   help='initial controller: "naive", "tuned", "fitted", or a policy file name, '
                        'e.g. v7a.npz')
    p.add_argument("--arm", choices=["sim", "real"], default="sim")
    p.add_argument("--serial", default=None,
                   help='real arm serial port, e.g. "COM5" or "/dev/ttyACM0" (needed with --arm real)')
    p.add_argument("--pad-policies", default=",".join(DEFAULT_PAD_POLICIES),
                   help="comma-separated policies the pad's A button cycles through after the DLS presets")
    p.add_argument("--no-pad", action="store_true", help="don't look for a gamepad")

    # The simulated servos (with --arm real: those of any sim arms added next to it).
    fit = FITTED_ACTUATOR
    p.add_argument("--ideal-sim", action="store_true",
                   help="simulated servos as vendored with the robot model (stiff, instant), "
                        "instead of the fit to the real arm; the four options below then can't be used")
    p.add_argument("--kp", type=float, default=None,
                   help=f"servo stiffness, N m/rad (fit: {fit.kp:g}; vendored: {IDEAL_ACTUATOR.kp:g})")
    p.add_argument("--kv", type=float, default=None,
                   help=f"servo damping, N m s/rad (fit: {fit.kv:g})")
    p.add_argument("--friction", type=float, default=None,
                   help=f"joint dry friction, N m (fit: {fit.friction:g})")
    p.add_argument("--delay-ms", type=float, default=None,
                   help=f"command delay, ms (fit: {1000 * fit.delay_s:.0f}, i.e. one control tick)")

    args = p.parse_args()
    if args.arm == "real" and args.serial is None:
        p.error("--arm real needs --serial")

    adjusted = [args.kp, args.kv, args.friction, args.delay_ms]
    if args.ideal_sim and any(value is not None for value in adjusted):
        p.error("--ideal-sim can't be combined with --kp, --kv, --friction or --delay-ms")
    if any(value is not None and value < 0 for value in adjusted):
        p.error("--kp, --kv, --friction and --delay-ms can't be negative")

    return args


def sim_actuator(args: argparse.Namespace) -> Actuator:
    """The simulated servos chosen on the command line: the fit (adjusted), or as vendored.

    Args:
        args: The command-line options.

    Returns:
        The servo settings for every simulated arm.
    """
    if args.ideal_sim:
        return IDEAL_ACTUATOR

    fit = FITTED_ACTUATOR
    delay_s = fit.delay_s if args.delay_ms is None else args.delay_ms / 1000

    return Actuator(
        kp=fit.kp if args.kp is None else args.kp,
        kv=fit.kv if args.kv is None else args.kv,
        friction=fit.friction if args.friction is None else args.friction,
        delay_s=delay_s,
    )


def open_real_arm(port: str) -> RealArm:
    """Connect to the real arm and turn torque on holding its current pose.

    Args:
        port: Serial port name.

    Returns:
        The enabled RealArm.
    """
    arm = RealArm(port)

    try:
        arm.enable()
    except Exception:
        arm.close()  # torque off again if enabling failed half-way
        raise

    return arm


def session_thread_main(session: Session, gui: PlaygroundGui, stop: threading.Event,
                        use_pad: bool, cycle: list[str]) -> None:
    """The session thread: open the pad here (SDL reads it in this thread), then tick until stop.

    Args:
        session: The session to drive.
        gui: Its GUI (redrawn after every tick, and driven by the pad).
        stop: Set to end the loop.
        use_pad: Whether to look for a gamepad.
        cycle: Controller choices for the pad's A button.
    """
    pad = open_pad() if use_pad else None
    before_tick = None

    if pad is not None:
        driver = PadDriver(gui, pad, cycle)
        before_tick = lambda: driver.tick(1.0 / CONTROL_HZ)  # noqa: E731 (a one-line callback)

    run_realtime(session, stop, gui.draw, before_tick=before_tick)


def wait_for_thread(thread: threading.Thread) -> None:
    """Wait until the session thread has finished, even through more Ctrl-C presses.

    A second Ctrl-C would otherwise cut the wait short, and the arm would park while the last
    tick may still be talking to the servos.

    Args:
        thread: The session thread (its stop event already set).
    """
    while thread.is_alive():
        try:
            thread.join()
        except KeyboardInterrupt:
            print("still stopping: waiting for the last tick before parking the arm")


def shutdown(stop: threading.Event, thread, gui, arm) -> None:
    """Stop everything, in the order that keeps the real arm safe.

    The session thread stops first (on the real arm: waited for, however long its tick takes
    and however often Ctrl-C is pressed meanwhile),
    then the web server, then the arm parks and torque goes off.

    Args:
        stop: The session thread's stop event.
        thread: The session thread.
        gui: The PlaygroundGui.
        arm: The real arm, or None in the sim.
    """
    stop.set()

    if arm is None:
        thread.join(timeout=SIM_JOIN_TIMEOUT_S)
    else:
        wait_for_thread(thread)

    gui.stop()

    if arm is not None:
        arm.close()  # park where it started, then torque off


def run_playground(args: argparse.Namespace, choices: list[str], arm: RealArm | None) -> None:
    """Build the session and GUI, run until Ctrl-C (or the session thread dies), then shut down.

    Args:
        args: The command-line options.
        choices: Every controller choice (from ``controller_choices``).
        arm: The enabled real arm, or None for the sim.
    """
    try:
        session = Session(args.policies_dir, controller=args.controller, real_arm=arm,
                          actuator=sim_actuator(args))
    except ValueError as error:
        raise SystemExit(str(error))

    gui = PlaygroundGui(session, host=args.host, port=args.port)
    print(f"playground running: open http://localhost:{gui.port} (Ctrl-C to stop)")
    if session.sim_available:
        a = session.actuator
        kinds = {IDEAL_ACTUATOR: "as vendored", FITTED_ACTUATOR: "fitted to the real arm"}
        kind = kinds.get(a, "fitted to the real arm, adjusted")
        print(f"simulated arms' servos {kind}: kp {a.kp:g} N m/rad, kv {a.kv:g}, friction "
              f"{a.friction:g} N m, delay {1000 * a.delay_s:.0f} ms")

    if arm is not None:
        print("the real arm is holding still: press Resume (or Start on the pad) to let it move")

    # The session ticks in a background thread; the main thread just waits for Ctrl-C.
    stop = threading.Event()
    cycle = pad_cycle(choices, args.pad_policies.split(","))
    thread = threading.Thread(target=session_thread_main,
                              args=(session, gui, stop, not args.no_pad, cycle), daemon=True)
    thread.start()

    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        shutdown(stop, thread, gui, arm)


def main() -> None:
    # On Windows, treat Ctrl-Break like Ctrl-C (a KeyboardInterrupt), so it too parks the real
    # arm and turns torque off rather than killing the process on the spot. It is also the only
    # interrupt another program (e.g. the tests) can send to just this process there.
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    args = parse_args()

    # Check the controller choice before starting anything, with a helpful message.
    choices = controller_choices(args.policies_dir)

    if args.controller not in choices:
        raise SystemExit(f"--controller {args.controller!r} is not one of {choices}")

    arm = open_real_arm(args.serial) if args.arm == "real" else None

    try:
        run_playground(args, choices, arm)
    finally:
        # Torque off whatever went wrong (e.g. the web port was taken). close() does nothing
        # the second time, after shutdown() already parked the arm.
        if arm is not None:
            arm.close()


if __name__ == "__main__":
    main()
