"""Gamepad input for the playground: each tick, turn one pad poll into GUI actions.

The pad doesn't talk to the session directly. It drives the GUI's own actions (see "actions
for the gamepad" in ``gui.py``), which change the same widgets and gizmos a mouse does. So the
panel always shows what the pad did, and a drag with the mouse is simply where the next stick
move starts from.

Controls (Xbox layout; stand behind the arm, facing the way it points at shoulder_pan = 0):

    left stick, triggers   move the target (Target mode) or the path centre (Trajectory mode).
                           Target mode with orientation assist on: stick up/down = out/in
                           from the base, left/right = swing around it in an arc.
    right stick           pitch (up = tip up) / roll of the target, or of the path
    A                      next controller in the pad list (see ``pad_cycle``)
    X                      next orientation preset: position -> level -> full
    LB / RB                speed down / up by 0.1
    Y                      switch Target <-> Trajectory mode
    B                      open / close the gripper (ignored while paused)
    Start                  pause / resume (on the real arm: resume is the go-ahead to move)

``PadDriver.tick`` runs in the session thread, before every session tick (``run_realtime``'s
``before_tick``), and the pad is opened in that same thread: SDL reads controller events in the
thread that started it. A pad that fails (unplugged) is dropped with one message; the
playground carries on with the mouse.

Read next: ``apps/playground.py``.
"""

from so101ik.controllers import DLS_PRESETS
from so101ik.gamepad import Gamepad, is_moving

#: Policies the A button cycles through after the DLS presets, if they're in the policies
#: folder. Cycling through every exported policy (dozens) would be useless on a pad; the
#: dropdown still offers them all.
DEFAULT_PAD_POLICIES = ("v24.npz", "v22_const.npz", "v22_ent-380M.npz")

#: Printed when no gamepad is connected (the playground then runs with the mouse only).
NO_PAD_MESSAGE = "no gamepad found: steer with the mouse"


def pad_cycle(choices: list[str], pad_policies: list[str]) -> list[str]:
    """The controllers the A button cycles through.

    Args:
        choices: Every controller choice the dropdown offers (see ``session.controller_choices``).
        pad_policies: Policy file names wanted on the pad, in order.

    Returns:
        The DLS presets ("naive", "tuned", "fitted"), then each wanted policy that is in
        ``choices``, in the given order.
    """
    presets = list(DLS_PRESETS)
    wanted = [name for name in pad_policies if name in choices]

    return presets + wanted


def open_pad() -> Gamepad | None:
    """Open the first connected gamepad, or say there is none.

    Returns:
        The Gamepad, or None (after printing NO_PAD_MESSAGE) if none is connected or pygame
        can't be loaded.
    """
    try:
        return Gamepad()
    except (RuntimeError, ImportError):
        print(NO_PAD_MESSAGE)
        return None


class PadDriver:
    """Polls a pad once per tick and calls the matching GUI actions.

    Attributes:
        active: False once the pad has failed; later ticks then do nothing.
    """


    def __init__(self, gui, pad, cycle: list[str]):
        """Drive this GUI from this pad.

        Args:
            gui: The PlaygroundGui whose actions the pad triggers.
            pad: Anything with ``poll() -> (axes, buttons)`` like ``gamepad.Gamepad``.
            cycle: Controller choices for the A button (see ``pad_cycle``).
        """
        self.gui = gui
        self.pad = pad
        self.cycle = cycle
        self.active = True
        self._held_before: dict = {}


    def tick(self, dt: float) -> None:
        """Read the pad once and act on it. Never raises: a failure drops the pad, not the sim.

        Args:
            dt: Time since the last tick, s (how far the sticks move the goal).
        """
        if not self.active:
            return

        try:
            self._tick(dt)
        except Exception as error:  # an unplugged pad, or anything else: keep the sim running
            print(f"gamepad stopped: {error}")
            self.active = False


    def _tick(self, dt: float) -> None:
        """One poll: buttons that went down since the last poll act once, then the sticks."""
        axes, held = self.pad.poll()
        pressed = {name for name, down in held.items() if down and not self._held_before.get(name)}
        self._held_before = held
        gui = self.gui

        if "a" in pressed:
            gui.cycle_controller(self.cycle)
        if "x" in pressed:
            gui.next_preset()
        if "lb" in pressed:
            gui.step_speed(-1)
        if "rb" in pressed:
            gui.step_speed(+1)
        if "y" in pressed:
            gui.toggle_mode()
        if "b" in pressed:
            gui.toggle_gripper()
        if "start" in pressed:
            gui.toggle_pause()

        # Only touch the goal when the sticks ask for it, so a mouse drag is never overwritten.
        if is_moving(axes):
            gui.nudge_goal(axes, dt)
