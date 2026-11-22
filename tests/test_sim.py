"""Tests for SimArm: the MuJoCo-simulated SO-101 behind the common Arm interface."""

import numpy as np

from so101ik.arm import CONTROL_HZ
from so101ik.sim import SimArm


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
