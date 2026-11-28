"""Tests for SimArm: the MuJoCo-simulated SO-101 behind the common Arm interface."""

import threading

import numpy as np
import pytest

from so101ik.arm import CONTROL_HZ
from so101ik.sim import KEY_RIGHT, KEY_SPACE, SimArm


def test_hold_position():
    """Commanding the current pose for 2 s keeps the arm there (small gravity sag only)."""
    arm = SimArm()
    q0 = np.zeros(5)
    arm.reset(q0)

    for _ in range(2 * CONTROL_HZ):
        arm.write_q_cmd(q0)

    assert np.max(np.abs(arm.read_q() - q0)) < 0.05


def test_tracks_step_command():
    """A 0.2 rad step on shoulder_pan is reached (within 0.02 rad) after 1 s."""
    arm = SimArm()
    q0 = np.zeros(5)
    arm.reset(q0)
    q_cmd = q0.copy()
    q_cmd[0] += 0.2

    for _ in range(CONTROL_HZ):
        arm.write_q_cmd(q_cmd)

    assert abs(arm.read_q()[0] - 0.2) < 0.02


def test_kinematics_agree():
    """After a reset to a random pose, numpy FK of read_q() matches MuJoCo's site position."""
    arm = SimArm()
    rng = np.random.default_rng(0)
    q = rng.uniform(arm.kin.q_lo, arm.kin.q_hi)
    arm.reset(q)
    p, _ = arm.kin.fk(arm.read_q())
    np.testing.assert_allclose(p, arm.site_pos(), atol=1e-6)


def test_zero_pose_not_in_collision():
    """The straight-out zero pose has no self- or floor collisions."""
    arm = SimArm()
    arm.reset(np.zeros(5))
    assert not arm.in_collision()


def _write_in_thread(arm: SimArm) -> threading.Thread:
    """Start a background thread that sends one command (blocks while the sim is paused)."""
    thread = threading.Thread(target=arm.write_q_cmd, args=(np.zeros(5),), daemon=True)
    thread.start()

    return thread


def test_pause_blocks_until_resumed():
    """Space pauses: write_q_cmd waits until space is pressed again."""
    arm = SimArm()
    arm.handle_key(KEY_SPACE)
    thread = _write_in_thread(arm)
    thread.join(timeout=0.2)
    assert thread.is_alive()  # still waiting while paused
    arm.handle_key(KEY_SPACE)
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_step_key_releases_one_tick():
    """While paused, the right arrow lets exactly one control tick through."""
    arm = SimArm()
    arm.handle_key(KEY_SPACE)
    arm.handle_key(KEY_RIGHT)
    first = _write_in_thread(arm)
    first.join(timeout=1.0)
    assert not first.is_alive()
    second = _write_in_thread(arm)
    second.join(timeout=0.2)
    assert second.is_alive()
    arm.handle_key(KEY_SPACE)  # unpause so the thread can finish
    second.join(timeout=1.0)


def test_starts_at_given_pose():
    """SimArm(q0=...) starts there, so the viewer never shows a teleport from the zero pose."""
    q0 = np.array([0.1, -1.0, 0.8, 0.9, 0.2])
    arm = SimArm(q0=q0)
    np.testing.assert_array_equal(arm.read_q(), q0)


def test_arms_share_one_model_but_not_state():
    """All SimArms in a process share one (read-only) model, ~100 MB, but each has its own state."""
    a, b = SimArm(), SimArm()
    assert a.model is b.model

    a.reset(np.zeros(5))
    b.reset(np.full(5, 0.3))
    a.write_q_cmd(np.full(5, -0.2))

    np.testing.assert_allclose(b.read_q(), np.full(5, 0.3))  # b is unaffected by a


def test_gripper_opens_and_closes():
    """set_gripper moves the jaw to the XML joint's upper limit (open) or lower limit (closed)
    over the following ticks; reset puts it back at 0."""
    arm = SimArm()
    low, high = arm.model.joint("gripper").range
    q_cmd = arm.read_q()

    for is_open, expected in ((True, high), (False, low)):
        arm.set_gripper(is_open)
        for _ in range(60):
            arm.write_q_cmd(q_cmd)
        assert arm.read_gripper() == pytest.approx(expected, abs=0.05)

    arm.set_gripper(True)
    arm.reset(q_cmd)
    arm.write_q_cmd(q_cmd)
    assert arm.read_gripper() == pytest.approx(0.0, abs=0.05)
