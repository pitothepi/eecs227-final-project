"""Tests for shape trajectories and the control loop."""

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.controllers import DLSController, within_tolerance
from so101ik.kinematics import HOME_Q
from so101ik.loop import run_loop, run_to_target
from so101ik.sim import SimArm
from so101ik.trajectories import DEFAULT_CENTER, circle, square

CENTER = np.array(DEFAULT_CENTER)


def test_circle_radius():
    """Every point of a circle is exactly `radius` from its center."""
    shape = circle(CENTER, radius=0.05, period_s=8.0)
    for t in np.linspace(0, 8, 50):
        assert np.isclose(np.linalg.norm(shape(t).pos - CENTER), 0.05, atol=1e-9)


def test_circle_period():
    """A circle returns to its start after one period."""
    shape = circle(CENTER, radius=0.05, period_s=8.0)
    np.testing.assert_allclose(shape(0.0).pos, shape(8.0).pos, atol=1e-12)


def test_circle_is_in_vertical_plane_facing_arm():
    """The circle spans up/down and left/right as seen from the base: no motion toward the base."""
    shape = circle(CENTER, radius=0.05, period_s=8.0)
    heading = CENTER[:2] / np.linalg.norm(CENTER[:2])
    for t in np.linspace(0, 8, 20):
        offset = shape(t).pos - CENTER
        assert abs(offset[:2] @ heading) < 1e-12


def test_square_corners_and_constant_speed():
    """A square visits its 4 corners at quarter periods and moves at constant speed along edges."""
    side, period = 0.08, 8.0
    shape = square(CENTER, side=side, period_s=period)
    corners = [shape(k * period / 4).pos for k in range(4)]
    for k in range(4):
        assert np.isclose(np.linalg.norm(corners[(k + 1) % 4] - corners[k]), side)
    times = np.linspace(0, period, 401)
    steps = np.linalg.norm(np.diff([shape(t).pos for t in times], axis=0), axis=1)
    np.testing.assert_allclose(steps, 4 * side / 400, rtol=1e-9)


def test_level_option_sets_pitch_weight():
    """level=True asks for pitch 0 with full pitch weight; otherwise orientation is free."""
    assert circle(CENTER, 0.05, 8.0, level=True)(0.0).w_pitch == 1.0
    assert circle(CENTER, 0.05, 8.0, level=True)(0.0).pitch == 0.0
    assert circle(CENTER, 0.05, 8.0)(0.0).w_pitch == 0.0


def test_default_shapes_reachable():
    """Every point of the default circle and square (level) is reachable by tuned DLS from HOME_Q."""
    arm = SimArm()
    dls = DLSController(arm.kin)
    for shape in (circle(CENTER, 0.05, 8.0, level=True), square(CENTER, 0.08, 8.0, level=True)):
        for t in np.linspace(0, 8, 16, endpoint=False):
            arm.reset(HOME_Q)
            target = shape(t)
            log = run_to_target(arm, dls, target, ticks=150)
            assert within_tolerance(log["err"][-1], target), f"t={t}: {log['err'][-1]}"


def test_run_loop_sim():
    """A 2 s run of DLS on a circle logs one complete row per tick."""
    arm = SimArm()
    arm.reset(HOME_Q)
    rows = run_loop(arm, DLSController(arm.kin), circle(CENTER, 0.05, 8.0), ticks=2 * CONTROL_HZ)
    assert len(rows) == 2 * CONTROL_HZ
    for key in ("t", "q", "q_cmd", "x", "target", "err", "step_us"):
        assert key in rows[0]
    assert np.isclose(rows[-1]["t"], (2 * CONTROL_HZ - 1) / CONTROL_HZ)


def test_run_loop_first_command_near_measured():
    """The loop starts its command at the measured joints, so the first command is one small step away."""
    arm = SimArm()
    arm.reset(HOME_Q)
    rows = run_loop(arm, DLSController(arm.kin), circle(CENTER, 0.05, 8.0), ticks=1)
    assert np.max(np.abs(rows[0]["q_cmd"] - HOME_Q)) <= 3.0 / CONTROL_HZ + 1e-9
