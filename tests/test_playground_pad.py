"""The gamepad in the playground: buttons and sticks reach the GUI, and a missing or failing pad
never stops the sim (so101play/pad.py). A scripted pad stands in for the real one."""

import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from so101ik.arm import CONTROL_HZ
from so101play import pad as pad_module
from so101play.gui import PlaygroundGui
from so101play.pad import NO_PAD_MESSAGE, PadDriver, open_pad, pad_cycle
from so101play.session import Session, run_realtime

#: Every axis at rest (sticks centred, triggers released).
REST = {"left_x": 0.0, "left_y": 0.0, "right_x": 0.0, "right_y": 0.0,
        "left_trigger": 0.0, "right_trigger": 0.0}

#: Left stick fully forward.
FORWARD = {**REST, "left_y": 1.0}

#: Every button up.
NO_BUTTONS = {name: False for name in ("a", "b", "x", "y", "lb", "rb", "start")}

#: The A list the tests cycle through (tiny_policy_dir holds a.npz and b.npz).
CYCLE = ["naive", "tuned", "a.npz"]

#: A comfortably reachable point, metres.
INSIDE = (0.25, 0.0, 0.20)

DT = 1.0 / CONTROL_HZ


def press(*names: str) -> dict:
    """A buttons dict with these buttons down."""
    return {**NO_BUTTONS, **{name: True for name in names}}


class ScriptedPad:
    """A fake gamepad: returns the given (axes, buttons) polls in order, then all at rest."""


    def __init__(self, polls: list[tuple[dict, dict]]):
        self.polls = list(polls)
        self.count = 0


    def poll(self) -> tuple[dict, dict]:
        self.count += 1

        if self.polls:
            return self.polls.pop(0)

        return dict(REST), dict(NO_BUTTONS)


class BrokenPad:
    """A gamepad that was unplugged: every poll raises, as pygame does for a lost controller."""


    def __init__(self):
        self.count = 0


    def poll(self) -> tuple[dict, dict]:
        self.count += 1
        raise RuntimeError("controller disconnected")


@pytest.fixture
def gui(tiny_policy_dir):
    """A real viser server on a free port, driving a fresh sim session; stopped after the test."""
    session = Session(tiny_policy_dir)
    playground = PlaygroundGui(session, host="127.0.0.1", port=0)
    yield playground
    playground.stop()


def drive(gui: PlaygroundGui, polls: list[tuple[dict, dict]], cycle: list[str] = CYCLE) -> PadDriver:
    """Run a PadDriver over these polls, one tick each; returns it."""
    driver = PadDriver(gui, ScriptedPad(polls), cycle)

    for _ in range(len(polls)):
        driver.tick(DT)

    return driver


def test_pad_cycle_keeps_only_policies_that_exist():
    """The A list is the DLS presets, then the named policies that are in the dropdown, in order."""
    choices = ["naive", "tuned", "fitted", "a.npz", "b.npz"]
    expected = ["naive", "tuned", "fitted", "b.npz", "a.npz"]

    assert pad_cycle(choices, ["b.npz", "zz.npz", "a.npz"]) == expected


def test_buttons_reach_the_gui(gui):
    """A, X, RB, Y, B, Start, one press each: controller, preset, speed, mode, gripper and pause
    all change once."""
    polls = [(REST, press(name)) for name in ("a", "x", "rb", "y", "b", "start")]

    drive(gui, polls)

    assert gui.session.rig(0).controller_name == "a.npz"
    assert gui.preset == "level"
    assert gui.speed.value == pytest.approx(0.6)
    assert gui.mode.value == "Trajectory"
    assert gui.session.gripper_open
    assert gui.session.paused


def test_lb_slows_down(gui):
    """LB lowers the speed by one step."""
    drive(gui, [(REST, press("lb"))])

    assert gui.speed.value == pytest.approx(0.4)


def test_a_held_button_acts_once(gui):
    """RB held down for 10 polls raises the speed by one step only."""
    drive(gui, [(REST, press("rb"))] * 10)

    assert gui.speed.value == pytest.approx(0.6)


def test_left_stick_drives_the_target(gui):
    """30 polls of left stick up at dt 1/30 move the target 0.10 m forward."""
    gui.target_gizmo.position = INSIDE
    gui.push_goal()

    drive(gui, [(FORWARD, NO_BUTTONS)] * 30)

    np.testing.assert_allclose(gui.session.target.pos, [0.35, 0.0, 0.20], atol=1e-6)


def test_sticks_at_rest_leave_a_dragged_goal_alone(gui):
    """With the sticks centred, the pad never overwrites where the mouse put the target."""
    gui.target_gizmo.position = (0.6, 0.0, 0.02)  # dragged out of reach
    gui.push_goal()

    drive(gui, [(REST, NO_BUTTONS)] * 5)

    np.testing.assert_allclose(gui.session.target.pos, [0.6, 0.0, 0.02], atol=1e-6)


def test_a_on_an_unloadable_policy_keeps_the_controller_and_says_why(gui, tiny_policy_dir):
    """A onto a corrupt .npz: no exception, arm 1 keeps its controller, its box shows a message."""
    (tiny_policy_dir / "bad.npz").write_bytes(b"not a policy")
    gui.rescan_policies()

    driver = drive(gui, [(REST, press("a"))], cycle=["tuned", "bad.npz"])

    assert driver.active
    assert gui.session.rig(0).controller_name == "tuned" == gui.controller.value
    assert "bad.npz" in gui.controller_message.content


def test_a_pad_that_fails_is_dropped_and_the_sim_keeps_running(gui, capsys):
    """A poll() that raises: tick() doesn't raise, the driver goes inactive with one message."""
    broken = BrokenPad()
    driver = PadDriver(gui, broken, CYCLE)

    for _ in range(3):
        driver.tick(DT)

    assert not driver.active and broken.count == 1
    assert capsys.readouterr().out.count("gamepad stopped") == 1
    assert gui.session.tick()  # the sim itself is fine


def test_open_pad_without_a_pad_says_so_once(monkeypatch, capsys):
    """With no controller connected, open_pad returns None and prints exactly one line."""

    def no_pad():
        raise RuntimeError("no game controller found (is it connected and paired?)")

    monkeypatch.setattr(pad_module, "Gamepad", no_pad)

    assert open_pad() is None
    assert capsys.readouterr().out == NO_PAD_MESSAGE + "\n"


def test_open_pad_is_quiet_on_this_machine():
    """In a fresh interpreter with no pad (WSL), open_pad prints only its one line: no banner, no audio errors."""
    code = "from so101play.pad import open_pad\nprint('PAD' if open_pad() else '', end='')\n"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    if "PAD" in out.stdout:
        pytest.skip("a gamepad is connected to this machine")

    assert (out.stdout + out.stderr).strip() == NO_PAD_MESSAGE


def test_before_tick_runs_even_while_paused(tiny_policy_dir):
    """run_realtime calls before_tick on every iteration, paused or not (so B can resume)."""
    session = Session(tiny_policy_dir)
    session.set_paused(True)
    calls = []
    stop = threading.Event()
    thread = threading.Thread(target=run_realtime, args=(session, stop),
                              kwargs={"before_tick": lambda: calls.append(1)})

    thread.start()
    time.sleep(0.2)
    stop.set()
    thread.join(timeout=2.0)

    assert len(calls) >= 3
    assert session.t == 0.0  # paused: no tick ran


@pytest.mark.parametrize("kind", ["truncated", "missing_key"])
def test_a_on_a_half_written_or_incomplete_policy_is_refused_too(gui, tiny_policy_dir, kind):
    """A onto a truncated .npz (training still exporting) or one missing arrays: refused with a message, pad kept."""
    good = (tiny_policy_dir / "a.npz").read_bytes()

    if kind == "truncated":
        (tiny_policy_dir / "bad.npz").write_bytes(good[: len(good) // 2])
    else:
        np.savez(tiny_policy_dir / "bad.npz", W0=np.zeros((2, 2)))

    gui.rescan_policies()

    driver = drive(gui, [(REST, press("a"))], cycle=["tuned", "bad.npz"])

    assert driver.active
    assert gui.session.rig(0).controller_name == "tuned" == gui.controller.value
    assert "bad.npz" in gui.controller_message.content
