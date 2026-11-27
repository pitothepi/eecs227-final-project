"""The teleop setpoint: how gamepad axes move it, and the limits that keep it inside the
workspace. No gamepad needed: the tests feed axis dicts straight to ``integrate``."""

import numpy as np
import pytest

from so101ik.gamepad import (PITCH_RATE, PRESETS, ROLL_RATE, WORKSPACE, Setpoint, change_speed,
                             integrate, is_moving, next_preset, to_target)
from so101ik.kinematics import Kinematics

#: Every axis at rest (sticks centred, triggers released).
REST = {"left_x": 0.0, "left_y": 0.0, "right_x": 0.0, "right_y": 0.0,
        "left_trigger": 0.0, "right_trigger": 0.0}

DT = 1.0 / 30


def start_setpoint() -> Setpoint:
    """A setpoint in the middle of the workspace."""
    return Setpoint(pos=np.array([0.25, 0.0, 0.20]), pitch=0.0, roll=0.0, preset="position", speed=1.0)


def test_setpoint_clamped_to_workspace():
    """Holding every stick and trigger at full for 100 s, either way, keeps the setpoint inside
    WORKSPACE, the pitch within ±90° and the roll within the wrist-roll joint's range."""
    kin = Kinematics()

    for sign in (1.0, -1.0):
        axes = {"left_x": sign, "left_y": sign, "right_x": sign, "right_y": sign,
                "left_trigger": float(sign < 0), "right_trigger": float(sign > 0)}
        sp = start_setpoint()

        for _ in range(int(100 / DT)):
            sp = integrate(sp, axes, DT, kin)

        radius = np.hypot(sp.pos[0], sp.pos[1])
        assert WORKSPACE["r_min"] - 1e-9 <= radius <= WORKSPACE["r_max"] + 1e-9
        assert WORKSPACE["z_min"] - 1e-9 <= sp.pos[2] <= WORKSPACE["z_max"] + 1e-9
        assert abs(sp.pitch) <= np.pi / 2 + 1e-9
        assert kin.q_lo[4] - 1e-9 <= sp.roll <= kin.q_hi[4] + 1e-9


def test_deadzone():
    """Small stick deflections (0.1, inside the dead zone) leave the setpoint where it is."""
    kin = Kinematics()
    axes = {**REST, "left_x": 0.1, "left_y": -0.1, "right_x": 0.1, "right_y": 0.1}
    sp = start_setpoint()

    moved = integrate(sp, axes, DT, kin)

    np.testing.assert_array_equal(moved.pos, sp.pos)
    assert (moved.pitch, moved.roll) == (sp.pitch, sp.roll)


def test_left_stick_up_moves_forward_at_the_linear_speed():
    """Left stick fully up for 1 s moves the setpoint +x (away from the base) by 0.10 m."""
    kin = Kinematics()
    axes = {**REST, "left_y": 1.0}
    sp = start_setpoint()

    for _ in range(30):
        sp = integrate(sp, axes, DT, kin)

    np.testing.assert_allclose(sp.pos, [0.35, 0.0, 0.20], atol=1e-9)


def test_preset_weights():
    """position = no orientation weights; level = pitch weighted and forced to 0; full = both."""
    sp = start_setpoint()
    sp.pitch, sp.roll = 0.4, 0.3

    weights = {}
    for preset in PRESETS:
        sp.preset = preset
        target = to_target(sp)
        weights[preset] = (target.w_pitch, target.w_roll, target.pitch)

    assert weights == {"position": (0.0, 0.0, 0.4), "level": (1.0, 0.0, 0.0), "full": (1.0, 1.0, 0.4)}


def test_next_preset_cycles_through_all_and_wraps():
    """X cycles position -> level -> full -> position."""
    assert [next_preset(p) for p in PRESETS] == ["level", "full", "position"]


def test_speed_steps_stay_in_range():
    """The bumpers change speed in steps of 0.1, never below 0.1 or above 1.0."""
    speeds = [1.0]
    for _ in range(15):
        speeds.append(change_speed(speeds[-1], -1))

    assert min(speeds) == 0.1
    assert change_speed(0.9, +1) == 1.0 and change_speed(1.0, +1) == 1.0


def load_teleop_app():
    """Import apps/teleop.py as a module (apps/ isn't a package)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "apps" / "teleop.py"
    spec = importlib.util.spec_from_file_location("teleop_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


class ScriptedPad:
    """A fake gamepad: left stick up for `forward_ticks`, then A once (switch), then B (exit)."""


    def __init__(self, forward_ticks: int):
        self.tick = 0
        self.forward_ticks = forward_ticks


    def poll(self) -> tuple[dict, dict]:
        self.tick += 1
        axes = dict(REST)
        buttons = {name: False for name in ("a", "b", "x", "y", "lb", "rb")}

        if self.tick <= self.forward_ticks:
            axes["left_y"] = 1.0
        elif self.tick == self.forward_ticks + 1:
            buttons["a"] = True
        else:
            buttons["b"] = True

        return axes, buttons


def test_teleop_loop_follows_the_stick_switches_on_a_and_stops_on_b():
    """In a headless sim, 1 s of left stick up moves the gripper forward (+x), A switches to the
    next controller, and B ends the loop."""
    from so101ik.controllers import make_controller
    from so101ik.kinematics import HOME_Q
    from so101ik.sim import SimArm

    app = load_teleop_app()
    kin = Kinematics()
    arm = SimArm(q0=HOME_Q)
    state = {"names": ["naive", "tuned"], "current": 1,
             "controllers": {name: make_controller(name, kin) for name in ("naive", "tuned")}}
    sp = app.start_setpoint(arm.read_q(), kin, speed=1.0)
    x_start = kin.task(arm.read_q())[0]

    app.teleop_loop(arm, None, ScriptedPad(forward_ticks=30), state, kin, sp, debug=False)

    assert kin.task(arm.read_q())[0] > x_start + 0.05
    assert state["current"] == 0


def test_is_moving_ignores_the_dead_zone():
    """Sticks inside the dead zone and released triggers are "not moving"; a stick or trigger press is."""
    assert not is_moving(REST)
    assert not is_moving({**REST, "left_x": 0.1, "right_y": -0.1})
    assert is_moving({**REST, "left_y": 0.5})
    assert is_moving({**REST, "right_trigger": 0.3})


def test_right_stick_up_tips_the_gripper_down_and_right_rolls_it_negative():
    """Right stick up for 0.5 s lowers the pitch by PITCH_RATE * 0.5; right lowers the roll by ROLL_RATE * 0.5."""
    kin = Kinematics()
    sp = start_setpoint()

    for _ in range(15):
        sp = integrate(sp, {**REST, "right_y": 1.0, "right_x": 1.0}, DT, kin)

    assert sp.pitch == pytest.approx(-PITCH_RATE * 0.5)
    assert sp.roll == pytest.approx(-ROLL_RATE * 0.5)
